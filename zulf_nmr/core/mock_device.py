"""A stand-in for the spectrometer, used when the program runs in simulation mode.

MockDevice speaks the device's protocol - SCPI commands and the binary blocks of
docs/protocol (embedded header, payload, CRC-32) - and FakeSerial presents it as a serial
port, so the program's real connection, drivers and experiment runner work against it
unchanged. The device keeps the state a real one keeps (shim currents, motor, AWG data,
the sequence of timed events) and records simulated ADC data while a sequence runs.

MockSettings switches on faults of the transmission - lost answers, damaged or mis-numbered
chunks, rejected AWG chunks - to exercise the repeat logic of the program.
"""

from __future__ import annotations

import logging
import random
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from zulf_nmr.core.binary_block import BlockError, build_block, parse_block
from zulf_nmr.core.scpi import header_matches, quote, unquote
from zulf_nmr.hardware.acquisition import ACQ_PAYLOAD_VERSION, ADC_CHANNELS
from zulf_nmr.hardware.awg import DATA_PAYLOAD_VERSION, DATA_RECORD, GATING_PAYLOAD_VERSION, GATING_RECORD

log = logging.getLogger(__name__)

J_COUPLING_HZ = 222.0
SHIM_SHIFT_HZ_PER_MA = 2.0
PHASE_JITTER_DEG = 45.0
FREQUENCY_JITTER_HZ = 0.75
AMPLITUDE_JITTER = 0.75
ADC_OFFSET = 32768
ADC_SCALE = 12000
MAX_AWG_RECORDS = 1 << 20
MOTOR_MOVE_S = 0.4
IDENTITY = "DM Technologies,ZULF-SCPI MOCK,0000,0.0"

_POLL_S = 0.002
_BLOCK_START = re.compile(rb" #(\d)")


@dataclass
class MockSettings:
    """What the mock device does wrong on purpose; read by the device while it runs, so a
    change takes effect at once. The percentages are the chance of the fault for every
    chunk exchanged; they apply only while `faults` is on."""

    faults: bool = False
    lost_reply_pct: float = 5.0
    damaged_chunk_pct: float = 5.0
    wrong_index_pct: float = 2.0
    awg_crc_error_pct: float = 5.0
    latency_ms: float = 0.0
    chunk_samples: int = 500
    max_transient_s: float = 3.0
    counts: Counter = field(default_factory=Counter, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    LIMITS = {
        "lost_reply_pct": (0.0, 100.0),
        "damaged_chunk_pct": (0.0, 100.0),
        "wrong_index_pct": (0.0, 100.0),
        "awg_crc_error_pct": (0.0, 100.0),
        "latency_ms": (0.0, 2000.0),
        "chunk_samples": (1, 100000),
        "max_transient_s": (0.0, 3600.0),
    }

    def values(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in ("faults", *self.LIMITS)}

    def restore(self, saved: dict[str, Any]) -> None:
        """Take the saved values that are valid; the others stay as they are."""
        if isinstance(saved.get("faults"), bool):
            self.faults = saved["faults"]
        for name, (low, high) in self.LIMITS.items():
            value = saved.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high:
                setattr(self, name, type(getattr(self, name))(value))

    def roll(self, kind: str, percent: float) -> bool:
        """True (and counted under kind) when a fault of this kind should happen now."""
        if not self.faults or percent <= 0 or random.random() * 100 >= percent:
            return False
        with self._lock:
            self.counts[kind] += 1
        return True

    def take_counts(self) -> Counter:
        """The faults made since the last call."""
        with self._lock:
            counts, self.counts = self.counts, Counter()
        return counts

    def reply_timeout_s(self) -> float:
        """How long the program waits for an answer: the replies come at once, apart from
        the delay set here."""
        return 0.5 + 3 * self.latency_ms / 1000

    def serial_factory(self) -> Callable[..., "FakeSerial"]:
        return lambda port, **_options: FakeSerial(MockDevice(self), timeout=_POLL_S * 25)


class FakeSerial:
    """The part of pyserial's interface the connection uses, in front of a MockDevice."""

    def __init__(self, device: "MockDevice", timeout: float) -> None:
        self._device = device
        self._timeout = timeout
        self._open = True
        self._lock = threading.Lock()
        self._pending: list[tuple[float, bytes]] = []
        self._ready = bytearray()

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def in_waiting(self) -> int:
        with self._lock:
            self._collect()
            return len(self._ready)

    def read(self, size: int = 1) -> bytes:
        deadline = time.monotonic() + self._timeout
        while self._open:
            with self._lock:
                self._collect()
                if self._ready:
                    data = bytes(self._ready[:size])
                    del self._ready[:size]
                    return data
            if time.monotonic() >= deadline:
                break
            time.sleep(_POLL_S)
        return b""

    def write(self, data: bytes) -> int:
        replies = self._device.feed(bytes(data))
        due = time.monotonic() + self._device.settings.latency_ms / 1000
        with self._lock:
            self._pending.extend((due, reply) for reply in replies)
        return len(data)

    def reset_input_buffer(self) -> None:
        with self._lock:
            self._pending.clear()
            self._ready.clear()

    def reset_output_buffer(self) -> None:
        pass

    def close(self) -> None:
        self._open = False

    def _collect(self) -> None:
        now = time.monotonic()
        due = [reply for at, reply in self._pending if at <= now]
        if due:
            self._pending = [(at, reply) for at, reply in self._pending if at > now]
            for reply in due:
                self._ready += reply


def _text(reply: str) -> bytes:
    return reply.encode("ascii") + b"\n"


def _block(block: bytes) -> bytes:
    length = str(len(block))
    return b"#" + str(len(length)).encode("ascii") + length.encode("ascii") + block + b"\n"


class MockDevice:
    """The spectrometer's firmware, as far as this program uses it."""

    def __init__(self, settings: MockSettings, rng: np.random.Generator | None = None) -> None:
        self.settings = settings
        self._rng = rng or np.random.default_rng()
        self._lock = threading.RLock()
        self._buffer = bytearray()
        self._waves = {ch: "sin" if self._rng.random() < 0.5 else "cos" for ch in ADC_CHANNELS}
        self._shim: dict[int, float] = {}
        self._digital: dict[int, int] = {}
        self._ranges: dict[int, int] = {}
        self._motor_target = "OUT"
        self._motor_busy_until = 0.0
        self._acq_rate_hz = 1000.0
        self._acq_duration_ms = 1000
        self._autostart: tuple[int, int] = (0, 1)
        self._awg_rate_hz = 1000.0
        self._reset_awg()
        self._reset_sequence()
        self._table = self._build_table()

    def feed(self, data: bytes) -> list[bytes]:
        """Bytes written to the port; the replies to the commands they complete."""
        replies: list[bytes] = []
        with self._lock:
            self._buffer += data
            while (command := self._next_command()) is not None:
                reply = self._handle(*command)
                if reply is not None:
                    replies.append(reply)
        return replies

    def _next_command(self) -> tuple[str, bytes | None] | None:
        buf = self._buffer
        while buf[:1] in (b"\r", b"\n"):
            del buf[0]
        if not buf:
            return None
        line_end = buf.find(b"\n")
        start = _BLOCK_START.search(buf, 0, 96)
        if start is not None and (line_end < 0 or start.start() < line_end):
            digits = int(start[1])
            head_end = start.end() + digits
            if len(buf) < head_end:
                return None
            try:
                length = int(buf[start.end():head_end])
            except ValueError:
                length = 0
            if len(buf) < head_end + length:
                return None
            text = buf[:start.start()].decode("ascii", errors="replace")
            block = bytes(buf[head_end:head_end + length])
            del buf[:head_end + length]
            return text, block
        if line_end < 0:
            return None
        text = buf[:line_end].decode("ascii", errors="replace")
        del buf[:line_end + 1]
        return text, None

    def _handle(self, text: str, block: bytes | None) -> bytes | None:
        header, _, args = text.strip().partition(" ")
        if not header:
            return None
        self._advance()
        for pattern, handler in self._table:
            if header_matches(header, pattern):
                return handler(args.strip(), block)
        log.debug("Mock device: unknown command %r", text)
        return _text("ERROR: unknown command") if header.endswith("?") else None

    def _build_table(self) -> list[tuple[str, Callable[[str, bytes | None], bytes | None]]]:
        return [
            ("*IDN?", lambda a, b: _text(IDENTITY)),
            ("*RST", self._on_reset),
            ("*CLS", lambda a, b: None),
            ("*OPC?", self._on_opc),
            (":MOTor:ZERO", self._on_motor_zero),
            (":MOTor:MOVE", self._on_motor_move),
            (":MOTor:POSition?", self._on_motor_position),
            (":MOTor:STATus?", self._on_motor_status),
            (":MOTor:CONFigure:SIZe", lambda a, b: None),
            (":SHIM:CURRent", self._on_shim_set),
            (":SHIM:CURRent?", self._on_shim_get),
            (":DIGital:STATe", self._on_digital_set),
            (":DIGital:STATe?", self._on_digital_get),
            (":SEQuence:RST", lambda a, b: self._reset_sequence()),
            (":SEQuence:ADD", self._on_sequence_add),
            (":SEQuence:LAST?", self._on_sequence_last),
            (":SEQuence:RUN", self._on_sequence_run),
            (":SEQuence:STATus?", lambda a, b: _text(quote(self._last_started))),
            (":AWG:RST", lambda a, b: self._reset_awg()),
            (":AWG:SAMPle:RATE", self._on_awg_rate_set),
            (":AWG:SAMPle:RATE?", lambda a, b: _text(f"{self._awg_rate_hz / 1e6:g}")),
            (":AWG:RANGe", self._on_awg_range_set),
            (":AWG:RANGe?", lambda a, b: _text(str(self._ranges.get(self._int(a), 1)))),
            (":AWG:RUN", lambda a, b: self._awg_started(self._now_ms())),
            (":AWG:DATA?", lambda a, b: self._on_awg_chunk("data", b)),
            (":AWG:GATing?", lambda a, b: self._on_awg_chunk("gating", b)),
            (":ACQuire:RUN", lambda a, b: self._acquisition_started(self._now_ms())),
            (":ACQuire:AUTostart", self._on_autostart_set),
            (":ACQuire:AUTostart?", lambda a, b: _text(f"{self._autostart[0]},{self._autostart[1]}")),
            (":ACQuire:SAMPle:RATE", self._on_acq_rate_set),
            (":ACQuire:SAMPle:RATE?", lambda a, b: _text(f"{self._acq_rate_hz / 1e3:g}")),
            (":ACQuire:DURation", self._on_acq_duration_set),
            (":ACQuire:DURation?", lambda a, b: _text(str(self._acq_duration_ms))),
            (":ACQuire:DATA:GET?", self._on_acq_chunk),
        ]

    @staticmethod
    def _int(text: str) -> int:
        try:
            return int(float(text.split(",")[0]))
        except ValueError:
            return 0

    def _on_reset(self, args: str, block: bytes | None) -> None:
        self._reset_awg()
        self._reset_sequence()

    def _on_opc(self, args: str, block: bytes | None) -> bytes:
        return _text("1" if self._finished() else "0")

    def _on_motor_zero(self, args: str, block: bytes | None) -> None:
        self._motor_target = "OUT"
        self._motor_busy_until = time.monotonic() + MOTOR_MOVE_S

    def _on_motor_move(self, args: str, block: bytes | None) -> None:
        self._motor_target = args.strip().upper() or "OUT"
        self._motor_busy_until = time.monotonic() + MOTOR_MOVE_S

    def _on_motor_position(self, args: str, block: bytes | None) -> bytes:
        busy = time.monotonic() < self._motor_busy_until
        return _text("OTHER" if busy else self._motor_target)

    def _on_motor_status(self, args: str, block: bytes | None) -> bytes:
        return _text("BUSY" if time.monotonic() < self._motor_busy_until else "IDLE")

    def _on_shim_set(self, args: str, block: bytes | None) -> None:
        channel, _, current = args.partition(",")
        try:
            self._shim[self._int(channel)] = float(current)
        except ValueError:
            log.debug("Mock device: bad :SHIM:CURRent argument %r", args)

    def _on_shim_get(self, args: str, block: bytes | None) -> bytes:
        return _text(f"{self._shim.get(self._int(args), 0.0):g}")

    def _on_digital_set(self, args: str, block: bytes | None) -> None:
        channel, _, state = args.partition(",")
        self._digital[self._int(channel)] = self._int(state)

    def _on_digital_get(self, args: str, block: bytes | None) -> bytes:
        return _text(str(self._digital.get(self._int(args), 0)))

    def _on_awg_rate_set(self, args: str, block: bytes | None) -> None:
        try:
            self._awg_rate_hz = float(args) * 1e6
        except ValueError:
            log.debug("Mock device: bad :AWG:SAMPle:RATE argument %r", args)

    def _on_awg_range_set(self, args: str, block: bytes | None) -> None:
        channel, _, range_ = args.partition(",")
        self._ranges[self._int(channel)] = self._int(range_)

    def _on_autostart_set(self, args: str, block: bytes | None) -> None:
        time_us, _, enable = args.partition(",")
        self._autostart = (self._int(time_us), self._int(enable))

    def _on_acq_rate_set(self, args: str, block: bytes | None) -> None:
        try:
            self._acq_rate_hz = float(args) * 1e3
        except ValueError:
            log.debug("Mock device: bad :ACQuire:SAMPle:RATE argument %r", args)

    def _on_acq_duration_set(self, args: str, block: bytes | None) -> None:
        self._acq_duration_ms = max(1, self._int(args))

    def _reset_awg(self) -> None:
        self._awg_records: dict[str, list[np.ndarray]] = {"data": [], "gating": []}
        self._awg_next_index = {"data": 0, "gating": 0}

    def _reset_sequence(self) -> None:
        self._events: list[tuple[int, str]] = []
        self._last_added: tuple[int, str] | None = None
        self._last_started = ""
        self._clock_start: float | None = None
        self._speed = 1.0
        self._executed = 0
        self._awg_run_ms: float | None = None
        self._acq_start_ms: float | None = None
        self._samples: np.ndarray | None = None
        self._samples_total = 0
        self._acq_origin_s = 0.0

    def _on_sequence_add(self, args: str, block: bytes | None) -> None:
        time_text, _, event = args.partition(",")
        self._last_added = (self._int(time_text), unquote(event))
        self._events.append(self._last_added)

    def _on_sequence_last(self, args: str, block: bytes | None) -> bytes:
        time_ms, event = self._last_added or (0, "")
        return _text(f"{time_ms},{quote(event)}")

    def _on_sequence_run(self, args: str, block: bytes | None) -> None:
        self._events.sort(key=lambda item: item[0])
        self._executed = 0
        self._awg_run_ms = None
        self._acq_start_ms = None
        self._samples = None
        self._speed = self._speed_for(self._planned_end_ms())
        self._clock_start = time.monotonic()

    def _planned_end_ms(self) -> float:
        """When the sequence will have finished, judging by its events alone."""
        last = max((time_ms for time_ms, _ in self._events), default=0)
        start = next((time_ms for time_ms, event in self._events
                      if header_matches(event.split(" ")[0], ":AWG:RUN")), None)
        if start is not None and self._autostart[1]:
            start += self._autostart[0] / 1000
        else:
            start = next((time_ms for time_ms, event in self._events
                          if header_matches(event.split(" ")[0], ":ACQuire:RUN")), None)
        return max(last, start + self._acq_duration_ms) if start is not None else last

    def _speed_for(self, end_ms: float) -> float:
        limit = self.settings.max_transient_s
        return max(1.0, end_ms / 1000 / limit) if limit > 0 else 1.0

    def _now_ms(self) -> float:
        """Time of the running sequence in ms; a command outside a sequence starts the clock."""
        if self._clock_start is None:
            self._clock_start = time.monotonic()
            self._speed = 1.0
        return (time.monotonic() - self._clock_start) * self._speed * 1000

    def _advance(self) -> None:
        """Carry out the events whose time has come and start the recording that is due."""
        if self._clock_start is None:
            return
        now = self._now_ms()
        while self._executed < len(self._events):
            time_ms, event = self._events[self._executed]
            if time_ms > now:
                break
            self._start_recording(time_ms, before_events=True)
            self._executed += 1
            self._last_started = event
            self._execute(event, time_ms)
        self._start_recording(now)

    def _execute(self, event: str, time_ms: float) -> None:
        header, _, args = event.partition(" ")
        if header_matches(header, ":AWG:RUN"):
            self._awg_started(time_ms)
        elif header_matches(header, ":ACQuire:RUN"):
            self._acquisition_started(time_ms)
        else:
            for pattern, handler in self._table:
                if header_matches(header, pattern):
                    handler(args.strip(), None)
                    break

    def _awg_started(self, time_ms: float) -> None:
        if self._awg_run_ms is None:
            self._awg_run_ms = time_ms
            if self._autostart[1]:
                self._acquisition_started(time_ms + self._autostart[0] / 1000, after_awg=True)

    def _acquisition_started(self, time_ms: float, after_awg: bool = False) -> None:
        if self._acq_start_ms is None:
            self._acq_start_ms = time_ms
            self._acq_origin_s = self._autostart[0] / 1e6 if after_awg else 0.0

    def _start_recording(self, up_to_ms: float, before_events: bool = False) -> None:
        """Record the data once the acquisition has started: the shim currents of that moment
        set the frequencies, so the events up to the start must have been carried out first
        (before_events: those at up_to_ms itself are not carried out yet)."""
        if self._samples is not None or self._acq_start_ms is None:
            return
        if up_to_ms < self._acq_start_ms or (before_events and up_to_ms == self._acq_start_ms):
            return
        self._samples_total = max(1, round(self._acq_duration_ms / 1000 * self._acq_rate_hz))
        self._samples = self._signal(self._samples_total)

    def _signal(self, n: int) -> np.ndarray:
        """(n, 8) raw ADC values: a line per channel, its frequency set by the shim current of
        that channel, with a random phase, frequency and amplitude offset for every recording."""
        t = self._acq_origin_s + np.arange(n) / self._acq_rate_hz
        columns = []
        for ch in ADC_CHANNELS:
            wave = np.sin if self._waves[ch] == "sin" else np.cos
            amplitude = self._rng.uniform(1 - AMPLITUDE_JITTER, 1 + AMPLITUDE_JITTER)
            frequency = (J_COUPLING_HZ + SHIM_SHIFT_HZ_PER_MA * self._shim.get(ch, 0.0)
                         + self._rng.uniform(-FREQUENCY_JITTER_HZ, FREQUENCY_JITTER_HZ))
            phase = np.deg2rad(self._rng.uniform(-PHASE_JITTER_DEG, PHASE_JITTER_DEG))
            signal = amplitude / ch * wave(2 * np.pi * frequency * t + phase)
            columns.append(np.clip(ADC_OFFSET + ADC_SCALE * signal, 0, 0xFFFF).astype("<u2"))
        return np.column_stack(columns)

    def _recorded(self) -> int:
        if self._samples is None or self._acq_start_ms is None:
            return 0
        elapsed_ms = self._now_ms() - self._acq_start_ms
        return int(min(self._samples_total, max(0.0, elapsed_ms / 1000 * self._acq_rate_hz)))

    def _finished(self) -> bool:
        if self._clock_start is None:
            return True
        if self._executed < len(self._events):
            return False
        return self._acq_start_ms is None or self._recorded() >= self._samples_total > 0

    def _on_awg_chunk(self, stream: str, block: bytes | None) -> bytes | None:
        """One chunk of :AWG:DATA? or :AWG:GATing?: stored when it is whole, in order and new."""
        s = self.settings
        if s.roll("AWG chunks rejected (CRC error)", s.awg_crc_error_pct):
            return _text("err-4")
        code = self._store_awg_chunk(stream, block or b"")
        if s.roll("lost replies", s.lost_reply_pct):
            return None
        return _text(f"err-{code}")

    def _store_awg_chunk(self, stream: str, data: bytes) -> int:
        try:
            parsed = parse_block(data)
        except BlockError as e:
            return 4 if "checksum" in str(e) else 3
        version, record = ((DATA_PAYLOAD_VERSION, DATA_RECORD) if stream == "data"
                           else (GATING_PAYLOAD_VERSION, GATING_RECORD))
        if (parsed.header_version != 2 or parsed.payload_version != version
                or len(parsed.payload) % record.itemsize):
            return 3
        expected = self._awg_next_index[stream]
        if parsed.chunk_index < expected:
            return 1
        if parsed.chunk_index > expected:
            return 2
        records = np.frombuffer(parsed.payload, dtype=record)
        if sum(len(r) for r in self._awg_records[stream]) + len(records) > MAX_AWG_RECORDS:
            return 5
        self._awg_records[stream].append(records)
        self._awg_next_index[stream] = expected + 1
        return 0

    def _on_acq_chunk(self, args: str, block: bytes | None) -> bytes | None:
        """:ACQuire:DATA:GET? <index>: the chunk once it is recorded, err-1 before that."""
        s = self.settings
        index = self._int(args)
        size = s.chunk_samples
        start, end = index * size, min((index + 1) * size, self._samples_total)
        if self._samples is None or index < 0 or start >= self._samples_total or self._recorded() < end:
            return _text("err-1")
        if s.roll("lost replies", s.lost_reply_pct):
            return None
        sent_index = index + 1 if s.roll("chunks with a wrong index", s.wrong_index_pct) else index
        block_bytes = bytearray(build_block(ACQ_PAYLOAD_VERSION, sent_index, self._samples[start:end].tobytes()))
        if s.roll("damaged chunks", s.damaged_chunk_pct):
            block_bytes[len(block_bytes) // 2] ^= 0xFF
        return _block(bytes(block_bytes))
