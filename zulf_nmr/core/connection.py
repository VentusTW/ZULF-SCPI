"""PyVISA / PySerial wrapper for SCPI communication."""

from __future__ import annotations

import json
import logging
import queue
import sys
import threading
from pathlib import Path
from typing import Callable, Union

import serial

from zulf_nmr.core.errors import english_error

log = logging.getLogger(__name__)

APP_DIR = (
    Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent.parent
)
DEFAULT_SYSTEM_CONFIG = APP_DIR / "config" / "system.json"

Message = Union[str, bytes]


class SCPIConnection:
    """Serial (USB CDC) link to the STM32 spectrometer.

    A background thread listens on the port all the time and splits the
    incoming stream into messages. Replies to queries are returned by
    query() / query_binary(); every message is also passed to the optional
    on_message callback (called from the listener thread).
    """

    TERMINATOR = b"\n"
    _READ_POLL_S = 0.05
    MAX_TEXT_BYTES = 1 << 16

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        timeout_s: float = 2.0,
        on_message: Callable[[Message], None] | None = None,
        serial_factory: Callable[..., serial.SerialBase] | None = None,
    ) -> None:
        """serial_factory(port, baudrate=, timeout=, write_timeout=) opens the port instead of
        pyserial - to put something else (the mock device) at the other end."""
        self.port = port
        self.baudrate = baudrate
        self.timeout_s = timeout_s
        self.on_message = on_message
        self._serial_factory = serial_factory or serial.serial_for_url

        self._serial: serial.SerialBase | None = None
        self._lock = threading.RLock()
        self._replies: queue.Queue[Message] = queue.Queue()
        self._listener: threading.Thread | None = None
        self._stop = threading.Event()
        self._listener_error: Exception | None = None

    @classmethod
    def from_config(
        cls,
        path: str | Path = DEFAULT_SYSTEM_CONFIG,
        on_message: Callable[[Message], None] | None = None,
    ) -> SCPIConnection:
        """Create a connection from the "connection" section of system.json."""
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)["connection"]
        return cls(
            port=cfg["port"],
            baudrate=cfg.get("baudrate", 115200),
            timeout_s=cfg.get("timeout_s", 2.0),
            on_message=on_message,
        )

    @property
    def is_connected(self) -> bool:
        return (
            self._serial is not None
            and self._serial.is_open
            and self._listener is not None
            and self._listener.is_alive()
        )

    def connect(self) -> None:
        """Open the port, discard stale bytes and start the listener thread."""
        if self.is_connected:
            return
        self.close()
        self._serial = self._serial_factory(
            self.port,
            baudrate=self.baudrate,
            timeout=self._READ_POLL_S,
            write_timeout=self.timeout_s,
        )
        self._serial.reset_input_buffer()
        self._serial.reset_output_buffer()
        self._replies = queue.Queue()
        self._listener_error = None
        self._stop.clear()
        self._listener = threading.Thread(
            target=self._listen, name=f"SCPI listener {self.port}", daemon=True
        )
        self._listener.start()

    def close(self) -> None:
        self._stop.set()
        if self._listener is not None:
            self._listener.join(timeout=1.0)
            self._listener = None
        if self._serial is not None:
            self._serial.close()
            self._serial = None

    def __enter__(self) -> SCPIConnection:
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def write(self, command: str) -> None:
        """Send a command that produces no reply."""
        self._send(command.encode("ascii") + self.TERMINATOR)

    def write_binary(self, command: str, payload: bytes) -> None:
        """Send a command followed by a #<hdr><bin> block."""
        self._send(self._with_block(command, payload))

    def query_block(self, command: str, payload: bytes, timeout_s: float | None = None) -> str:
        """Send a query with a #<hdr><bin> argument (e.g. :AWG:DATA? #...) and return its text reply."""
        reply = self._query(command, timeout_s, self._with_block(command, payload))
        if not isinstance(reply, str):
            raise TypeError(f"Expected text reply to {command!r}, got binary block")
        return reply

    def query_any(self, command: str, timeout_s: float | None = None) -> Message:
        """Send a query whose reply is either text (e.g. err-1) or a #<hdr><bin> block (bytes)."""
        return self._query(command, timeout_s)

    def _with_block(self, command: str, payload: bytes) -> bytes:
        length = str(len(payload)).encode("ascii")
        if len(length) > 9:
            raise ValueError("Binary block too large for a definite-length header")
        header = b"#" + str(len(length)).encode("ascii") + length
        return command.encode("ascii") + b" " + header + payload + self.TERMINATOR

    def query(self, command: str, timeout_s: float | None = None) -> str:
        """Send a query and return the text reply without the terminator."""
        reply = self._query(command, timeout_s)
        if not isinstance(reply, str):
            raise TypeError(f"Expected text reply to {command!r}, got binary block")
        return reply

    def query_float(self, command: str, name: str | None = None) -> float:
        """Send a query whose reply is one number; name is the command named in an error."""
        reply = self.query(command).strip()
        try:
            return float(reply)
        except ValueError:
            raise ValueError(f"Unexpected {name or command} reply: {reply!r}") from None

    def query_binary(self, command: str, timeout_s: float | None = None) -> bytes:
        """Send a query that answers with a #<hdr><bin> block; return the payload."""
        reply = self._query(command, timeout_s)
        if not isinstance(reply, bytes):
            raise TypeError(f"Expected binary block in reply to {command!r}, got {reply!r}")
        return reply

    def _query(self, command: str, timeout_s: float | None, data: bytes | None = None) -> Message:
        """Send command (or data, the whole message when it carries a block) and wait for the reply."""
        with self._lock:
            while True:
                try:
                    stale = self._replies.get_nowait()
                except queue.Empty:
                    break
                log.debug("Discarding unrequested message: %r", stale)
            if data is None:
                self.write(command)
            else:
                self._send(data)
            timeout = self.timeout_s if timeout_s is None else timeout_s
            try:
                return self._replies.get(timeout=timeout)
            except queue.Empty:
                self._raise_if_listener_failed()
                raise TimeoutError(f"No reply to {command!r} within {timeout} s") from None

    def _send(self, data: bytes) -> None:
        with self._lock:
            self._require_connected().write(data)

    def _require_connected(self) -> serial.SerialBase:
        self._raise_if_listener_failed()
        if not self.is_connected:
            raise ConnectionError("Not connected - call connect() first")
        return self._serial

    def _raise_if_listener_failed(self) -> None:
        if self._listener_error is not None:
            raise ConnectionError(f"Connection lost: {english_error(self._listener_error)}") \
                from self._listener_error

    def _listen(self) -> None:
        buf = bytearray()
        try:
            while not self._stop.is_set():
                chunk = self._serial.read(max(1, self._serial.in_waiting))
                if not chunk:
                    continue
                buf += chunk
                for message in self._parse(buf):
                    self._dispatch(message)
        except Exception as e:
            if not self._stop.is_set():
                log.error("SCPI listener stopped: %s", english_error(e))
                self._listener_error = e

    def _parse(self, buf: bytearray) -> list[Message]:
        """Extract complete messages from buf (consumed in place)."""
        messages: list[Message] = []
        while True:
            while buf[:1] in (b"\r", b"\n"):
                del buf[0]
            if not buf:
                break
            block = self._block_length(buf)
            if block is None:
                break
            if block:
                start, length = block
                if len(buf) < start + length:
                    break
                messages.append(bytes(buf[start : start + length]))
                del buf[: start + length]
                continue
            end = buf.find(self.TERMINATOR)
            if end < 0:
                if len(buf) > self.MAX_TEXT_BYTES:
                    log.warning("Discarding %d bytes without a line end from the device", len(buf))
                    buf.clear()
                break
            messages.append(buf[:end].decode("ascii", errors="replace").rstrip("\r"))
            del buf[: end + 1]
        return messages

    @staticmethod
    def _block_length(buf: bytearray) -> tuple[int, int] | tuple[()] | None:
        """(payload start, payload length) of a #<n><length> header at the start of buf;
        () if buf does not start with one; None if more bytes are needed to tell."""
        if buf[:1] != b"#":
            return ()
        if len(buf) < 2:
            return None
        n_digits = buf[1] - ord("0")
        if not 1 <= n_digits <= 9:
            return ()
        if len(buf) < 2 + n_digits:
            return None
        digits = bytes(buf[2 : 2 + n_digits])
        if not digits.isdigit():
            return ()
        return 2 + n_digits, int(digits)

    def _dispatch(self, message: Message) -> None:
        if self.on_message is not None:
            try:
                self.on_message(message)
            except Exception:
                log.exception("on_message callback failed")
        self._replies.put(message)
