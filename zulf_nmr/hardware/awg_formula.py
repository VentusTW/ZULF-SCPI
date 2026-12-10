"""AWG waveforms from formulas: a small, safe expression language and the .npz writer.

A formula gives the current of one channel in mA as a function of the time t in
seconds after :AWG:RUN, e.g. "200 * pulse(5*ms, 15*ms)" or "5 * sin(2*pi*300*t)".
A channel can be made of segments (piecewise): each segment has its own formula and
its start and stop time (an empty start continues the previous segment, an empty stop
runs to the next one); tau is the time from the start of the segment, and the times
given to the shapes (step, pulse, ramp, gauss, hann, chirp) count from it too, e.g.
pulse(15*ms, 30*ms) in a segment starting at 16 ms is on from 31 to 46 ms. Outside all
segments the channel is 0.
data(n) is channel n of an opened .npz file (SourceData), so files without
formulas can be edited too, e.g. "0.5 * data(1) + 3 * sin(2*pi*50*t)".
A formula may also use the name of a sweep parameter (e.g. "A * sin(2*pi*f*t)"); its value
is given when the formula is evaluated (variables), and a series of files is made by
evaluating it once for each value.
Only numbers, the names in NAMES, arithmetic, comparisons and calls of the
functions in NAMES are accepted - the formula is checked before it is evaluated,
so it cannot run any other Python code.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from zulf_nmr.hardware.awg import (
    N_CHANNELS,
    RANGE_FULL_SCALE_A,
    AwgRange,
    AwgWaveform,
    load_awg_npz,
)

MAX_SAMPLES = 1_000_000
IDEAL_OVERSAMPLE = 32
IDEAL_MAX_POINTS = 400_000
ALIAS_WARNING_SHARE = 0.05
PARAMETER_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,15}")


def _shapes(t: np.ndarray) -> dict[str, object]:
    """Waveform building blocks; times in seconds, frequencies in Hz."""

    def step(t0):
        """1 from t0 on, 0 before."""
        return (t >= t0).astype(float)

    def pulse(t0, t1):
        """1 from t0 to t1, 0 elsewhere."""
        return ((t >= t0) & (t < t1)).astype(float)

    def ramp(t0, t1):
        """0 before t0, rising linearly to 1 at t1, 1 after."""
        return np.clip((t - t0) / (t1 - t0), 0.0, 1.0)

    def gauss(t0, sigma):
        """Gaussian bell centred at t0, height 1."""
        return np.exp(-0.5 * ((t - t0) / sigma) ** 2)

    def hann(t0, t1):
        """Smooth window: 0 at t0, 1 in the middle, 0 at t1, 0 outside."""
        x = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
        return np.where((t >= t0) & (t < t1), np.sin(np.pi * x) ** 2, 0.0)

    def chirp(f0, f1, t0, t1):
        """Sine sweeping linearly from f0 to f1 between t0 and t1, 0 outside."""
        tau = t - t0
        phase = 2 * np.pi * (f0 * tau + 0.5 * (f1 - f0) / (t1 - t0) * tau**2)
        return np.where((t >= t0) & (t < t1), np.sin(phase), 0.0)

    return {"step": step, "pulse": pulse, "ramp": ramp, "gauss": gauss, "hann": hann, "chirp": chirp}


def root(x, n, t: np.ndarray | None = None) -> np.ndarray:
    """n-th root of x; an odd whole n also takes a negative x: root(-8, 3) = -2.
    t, when given, is only used to say where x is negative."""
    x, n = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(n, dtype=float))
    if (n == 0).any():
        raise FormulaError("root(x, n): n must not be 0")
    bad = (x < 0) & (np.mod(n, 2) != 1)
    if bad.any():
        where = ""
        if t is not None and bad.shape == np.shape(t):
            where = f" at t = {t[bad][0] * 1000:g} ms"
        raise FormulaError(f"root of a negative number{where} - only an odd whole n takes x < 0")
    return np.sign(x) * np.abs(x) ** (1 / n)


MATH = {
    "sin": np.sin, "cos": np.cos,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "log": np.log, "log10": np.log10, "sqrt": np.sqrt, "root": root,
    "abs": np.abs, "sign": np.sign, "floor": np.floor, "ceil": np.ceil, "round": np.round,
    "min": np.minimum, "max": np.maximum,
}
UNITS = {
    "s": 1.0, "sec": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9,
    "Hz": 1.0, "kHz": 1e3, "MHz": 1e6,
    "mA": 1.0, "uA": 1e-3, "A": 1e3,
}
CONSTANTS = {"pi": np.pi, "e": np.e, **UNITS}

_NUMBER_UNIT = re.compile(
    r"(?<![\w.])((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*("
    + "|".join(sorted(UNITS, key=len, reverse=True)) + r")(?![\w.])"
)


def normalise(text: str) -> str:
    """The formula as Python: ^ is a power, a unit after a number multiplies it, µs is us."""
    text = text.replace("µ", "u").replace("μ", "u").replace("^", "**")
    return _NUMBER_UNIT.sub(lambda m: f"({m.group(1)}*{m.group(2)})", text)


SHAPES = ("step", "pulse", "ramp", "gauss", "hann", "chirp")
ARITY = {"min": 2, "max": 2, "root": 2, "step": 1, "pulse": 2, "ramp": 2, "gauss": 2, "hann": 2, "chirp": 4, "data": 1}
NAMES = ("t", "tau", *CONSTANTS, *MATH, *SHAPES, "data")


@dataclass(frozen=True)
class SourceData:
    """Samples of an opened .npz file, used by data(n) in formulas."""

    currents_mA: np.ndarray
    sample_rate_hz: float
    name: str = ""

    def channel(self, n, t: np.ndarray) -> np.ndarray:
        """Channel n (1-4) at the times t: the sample in force at each time (the AWG
        holds every value until the next sample), 0 after the end of the file."""
        if not (isinstance(n, (int, float)) and float(n).is_integer() and 1 <= n <= N_CHANNELS):
            raise FormulaError(f"data() takes a channel number 1-{N_CHANNELS}, got {n!r}")
        index = np.floor(t * self.sample_rate_hz + 1e-9).astype(int)
        inside = (index >= 0) & (index < len(self.currents_mA))
        values = np.zeros_like(t)
        values[inside] = self.currents_mA[index[inside], int(n) - 1]
        return values


_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name, ast.Load, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd,
    ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
)


class FormulaError(ValueError):
    pass


class _FloatNumbers(ast.NodeTransformer):
    """Every whole number of a formula as a float, so that a power like 2**10**7 overflows
    at once instead of being computed exactly, with millions of digits, for minutes."""

    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        if isinstance(node.value, int):
            try:
                value = float(node.value)
            except OverflowError:
                raise FormulaError("a number in the formula is too large") from None
            return ast.copy_location(ast.Constant(value), node)
        return node


def parameter_name_error(name: str) -> str | None:
    """Why a sweep parameter cannot have this name; None when it can."""
    if not PARAMETER_NAME.fullmatch(name):
        return "the name must be 1-16 letters, digits or _, not starting with a digit"
    if name in NAMES:
        return f"'{name}' is already used by the formulas (time, a unit, a constant or a function)"
    return None


def check_formula(text: str, extra_names: Iterable[str] = ()) -> ast.Expression:
    """Parse a formula and make sure it uses only allowed names and operations;
    extra_names are the names of sweep parameters."""
    if len(text) > 2000:
        raise FormulaError("formula is too long")
    try:
        tree = ast.parse(normalise(text), mode="eval")
    except SyntaxError:
        missing = text.count("(") - text.count(")")
        if missing > 0:
            raise FormulaError(f"missing {')' * missing}") from None
        if missing < 0:
            raise FormulaError(f"{-missing} ')' too many") from None
        end = text.rstrip()[-1:]
        if end and end in "+-*/^%,.":
            raise FormulaError(f"unfinished - ends with '{end}'") from None
        raise FormulaError("syntax error") from None
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise FormulaError(f"'{type(node).__name__}' is not allowed")
        if isinstance(node, ast.Name) and node.id in (*MATH, *SHAPES, "data") and id(node) not in called:
            raise FormulaError(f"{node.id} is a function - write {node.id}(...)")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise FormulaError(f"{node.value!r} is not a number")
        if isinstance(node, ast.Name) and node.id not in NAMES and node.id not in extra_names:
            raise FormulaError(f"unknown name '{node.id}'")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in (*MATH, *SHAPES, "data"):
                raise FormulaError("only the listed functions can be called")
            if node.keywords:
                raise FormulaError("use positional arguments only")
            expected = ARITY.get(node.func.id, 1)
            if len(node.args) != expected:
                raise FormulaError(f"{node.func.id}() takes {expected} argument(s), got {len(node.args)}")
    return ast.fix_missing_locations(_FloatNumbers().visit(tree))


def evaluate_formula(text: str, t: np.ndarray, source: SourceData | None = None,
                     tau: np.ndarray | None = None, variables: Mapping[str, float] | None = None) -> np.ndarray:
    """Values of a formula (mA) at the times t (s); an empty formula is 0. tau is the
    time from the start of the segment (t when not given); the shapes take their times
    from the start of the segment as well. variables: the values of sweep parameters."""
    if not text.strip():
        return np.zeros_like(t)
    variables = variables or {}
    tree = check_formula(text, variables)

    def data(n):
        if source is None:
            raise FormulaError("data() needs a file - open one with Open...")
        return source.channel(n, t)

    segment_time = t if tau is None else tau
    names = {"t": t, "tau": segment_time, **CONSTANTS, **MATH, "root": lambda x, n: root(x, n, t),
             **_shapes(segment_time), "data": data, **variables}
    try:
        with np.errstate(all="ignore"):
            value = eval(compile(tree, "<formula>", "eval"), {"__builtins__": {}}, names)
        value = np.broadcast_to(np.asarray(value, dtype=float), t.shape).copy()
    except FormulaError:
        raise
    except TypeError as e:
        raise FormulaError(f"wrong arguments: {e}") from None
    except OverflowError:
        raise FormulaError("a number in the formula is too large") from None
    except Exception as e:
        raise FormulaError(str(e)) from None
    if not np.isfinite(value).all():
        bad = t[~np.isfinite(value)][0]
        raise FormulaError(f"not a finite number at t = {bad * 1000:g} ms "
                           "(e.g. division by 0, log of 0, a fractional power of a negative number)")
    return value


@dataclass
class Segment:
    """One piece of a channel: formula from start_ms to stop_ms (text as typed; an empty
    start is 0, an empty stop is the end of the sequence)."""

    formula: str = ""
    start_ms: str = ""
    stop_ms: str = ""


@dataclass
class ChannelFormula:
    segments: list[Segment] = field(default_factory=lambda: [Segment()])
    range_: AwgRange = AwgRange.HIGH

    @classmethod
    def single(cls, formula: str, range_: AwgRange = AwgRange.HIGH) -> ChannelFormula:
        """One segment over the whole sequence."""
        return cls([Segment(formula)], range_)

    @property
    def formula(self) -> str:
        """The formula of a channel with one segment over the whole sequence, else ""."""
        if len(self.segments) == 1 and not (self.segments[0].start_ms.strip() or self.segments[0].stop_ms.strip()):
            return self.segments[0].formula
        return ""

    def uses_data(self) -> bool:
        return any("data" in s.formula for s in self.segments)


def _bound_ms(text: str, default: float, what: str) -> float:
    text = text.strip().replace(",", ".")
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        raise FormulaError(f"{what} {text!r} is not a number of ms") from None


def evaluate_channel(channel: ChannelFormula, t: np.ndarray, duration_ms: float,
                     source: SourceData | None = None, variables: Mapping[str, float] | None = None) -> np.ndarray:
    """Values (mA) of a channel at the times t (s): every segment's formula in its time
    range, 0 outside them. Segments must lie within 0..duration_ms and not overlap.

    An empty start is where the previous segment stops (0 for the first); an empty stop
    is where the next segment starts, if that is given, else the end of the sequence."""
    values = np.zeros_like(t)
    ranges: list[tuple[float, float, int]] = []
    segments = channel.segments
    many = len(segments) > 1
    previous_stop = 0.0
    for number, segment in enumerate(segments, start=1):
        label = f"segment {number}: " if many else ""
        try:
            start = _bound_ms(segment.start_ms, previous_stop, "start")
            next_start = duration_ms
            if number < len(segments) and segments[number].start_ms.strip():
                next_start = _bound_ms(segments[number].start_ms, duration_ms, "start of the next segment")
            stop = _bound_ms(segment.stop_ms, next_start, "stop")
            previous_stop = stop
            if not segment.start_ms.strip() and number > 1 and start >= duration_ms:
                raise FormulaError("type t_start - the previous segment already lasts to the end")
            if start < 0:
                raise FormulaError(f"start {start:g} ms is before 0")
            if stop > duration_ms + 1e-9:
                raise FormulaError(f"stop {stop:g} ms is after the end of the sequence ({duration_ms:g} ms)")
            if stop <= start:
                raise FormulaError(f"stop {stop:g} ms must be after start {start:g} ms")
            for other_start, other_stop, other in ranges:
                if start < other_stop and other_start < stop:
                    raise FormulaError(f"{start:g}-{stop:g} ms overlaps segment {other} "
                                       f"({other_start:g}-{other_stop:g} ms)")
            ranges.append((start, stop, number))
            inside = (t >= start / 1000 - 1e-12) & (t < stop / 1000 - 1e-12)
            if inside.any() and segment.formula.strip():
                values[inside] = evaluate_formula(segment.formula, t[inside], source, t[inside] - start / 1000,
                                                  variables)
            elif segment.formula.strip():
                check_formula(segment.formula, variables or ())
        except FormulaError as e:
            raise FormulaError(f"{label}{e}") from None
    return values


def segments_json(channels: list[ChannelFormula]) -> str:
    return json.dumps([[[s.formula, s.start_ms, s.stop_ms] for s in ch.segments] for ch in channels])


def segments_from_json(text: str) -> list[list[Segment]]:
    """Segments of every channel from segments_json(); raises ValueError if damaged."""
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("segments: not a list")
    channels = []
    for channel in data:
        if not isinstance(channel, list) or not channel:
            raise ValueError("segments: a channel without segments")
        segments = []
        for item in channel:
            if not (isinstance(item, list) and len(item) == 3 and all(isinstance(x, str) for x in item)):
                raise ValueError("segments: damaged segment")
            segments.append(Segment(*item))
        channels.append(segments)
    return channels


def sample_times(sample_rate_hz: float, duration_ms: float) -> np.ndarray:
    n = int(round(sample_rate_hz * duration_ms / 1000))
    if n < 1:
        raise ValueError("the duration is shorter than one sample")
    if n > MAX_SAMPLES:
        raise ValueError(f"{n} samples - at most {MAX_SAMPLES}")
    return np.arange(n) / sample_rate_hz


def ideal_signal(channel: ChannelFormula, sample_rate_hz: float, duration_ms: float,
                 source: SourceData | None = None, variables: Mapping[str, float] | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """(times in s, values in mA) of a channel's formulas on a time grid much finer than the
    sample rate (up to IDEAL_OVERSAMPLE points per sample): what the formulas describe,
    before sampling."""
    samples = max(int(round(sample_rate_hz * duration_ms / 1000)), 1)
    factor = max(2, min(IDEAL_OVERSAMPLE, IDEAL_MAX_POINTS // samples))
    t = np.arange(samples * factor) / (sample_rate_hz * factor)
    return t, evaluate_channel(channel, t, duration_ms, source, variables)


def share_above_nyquist(t: np.ndarray, values: np.ndarray, sample_rate_hz: float) -> float:
    """Share (0..1) of a signal's energy, its mean left out, above half the sample rate:
    the part that sampling cannot represent and folds back as aliasing."""
    if len(values) < 2:
        return 0.0
    varying = values - values.mean()
    power = np.abs(np.fft.rfft(varying)) ** 2
    total = float(power.sum())
    if total <= 1e-18 * len(values):
        return 0.0
    above = np.fft.rfftfreq(len(values), t[1] - t[0]) > sample_rate_hz / 2
    return float(power[above].sum()) / total


def build_waveform(
    channels: list[ChannelFormula],
    sample_rate_hz: float,
    duration_ms: float,
    max_sample_rate_hz: float = 10000,
    max_amplitude_A: float = 1.0,
    source: SourceData | None = None,
    variables: Mapping[str, float] | None = None,
) -> tuple[AwgWaveform | None, list[str], list[str | None]]:
    """Evaluate the 4 channel formulas.

    Returns (waveform, general errors, one error or None per channel). The waveform
    is None only when the time axis is wrong; a channel with an error is 0 in it, so
    it can still be previewed - save it only when there are no errors at all.
    The checks are those of load_awg_npz.
    """
    errors: list[str] = []
    channel_errors: list[str | None] = [None] * N_CHANNELS
    if not 0 < sample_rate_hz <= max_sample_rate_hz:
        errors.append(f"sample rate must be in (0, {max_sample_rate_hz:g}] Hz")
    try:
        t = sample_times(sample_rate_hz, duration_ms) if not errors else None
    except ValueError as e:
        errors.append(str(e))
        t = None
    if t is None:
        return None, errors, channel_errors

    currents = np.zeros((len(t), N_CHANNELS))
    for i, ch in enumerate(channels):
        try:
            values_mA = evaluate_channel(ch, t, duration_ms, source, variables)
        except FormulaError as e:
            channel_errors[i] = str(e)
            continue
        full_scale_mA = RANGE_FULL_SCALE_A[ch.range_] * 1000
        limit_mA = min(full_scale_mA, max_amplitude_A * 1000)
        peak = float(np.abs(values_mA).max(initial=0))
        if peak > limit_mA:
            where = t[np.argmax(np.abs(values_mA))] * 1000
            channel_errors[i] = (f"{peak:.4g} mA at {where:g} ms exceeds +/-{limit_mA:g} mA "
                                 f"({'LOW' if ch.range_ == AwgRange.LOW else 'HIGH'} range)")
            continue
        currents[:, i] = values_mA / 1000
    waveform = AwgWaveform(currents, float(sample_rate_hz), tuple(ch.range_ for ch in channels))
    return waveform, errors, channel_errors


def save_waveform(path: str | Path, waveform: AwgWaveform, channels: list[ChannelFormula],
                  duration_ms: float, max_sample_rate_hz: float = 10000, max_amplitude_A: float = 1.0,
                  source: SourceData | None = None, variables: Mapping[str, float] | None = None) -> AwgWaveform:
    """Write the .npz (with the formulas - and the data() source if they use it - so the
    file can be edited again) and read it back with load_awg_npz to make sure the
    experiment will accept it. variables (one sweep parameter) are written with it."""
    path = Path(path)
    extra = {}
    if variables:
        name, value = next(iter(variables.items()))
        extra = {"parameter_name": name, "parameter_value": float(value)}
    if source is not None and any(ch.uses_data() for ch in channels):
        extra |= {"data_currents_A": source.currents_mA / 1000, "data_sample_rate_hz": source.sample_rate_hz}
    np.savez(
        path,
        currents_A=waveform.currents_A,
        sample_rate_hz=waveform.sample_rate_hz,
        ranges=np.array([int(r) for r in waveform.ranges]),
        formulas=np.array([ch.segments[0].formula for ch in channels]),
        segments=np.array(segments_json(channels)),
        duration_ms=float(duration_ms),
        **extra,
    )
    return load_awg_npz(path, max_sample_rate_hz=max_sample_rate_hz, max_amplitude_A=max_amplitude_A)


def saved_variable(path: str | Path) -> tuple[str, float] | None:
    """(name, value) of the sweep parameter a file was saved with, None when it has none."""
    with np.load(path, allow_pickle=False) as data:
        if "parameter_name" not in data.files or "parameter_value" not in data.files:
            return None
        name = str(data["parameter_name"])
        return (name, float(data["parameter_value"])) if parameter_name_error(name) is None else None


def open_for_editing(path: str | Path, max_sample_rate_hz: float = 10000, max_amplitude_A: float = 1.0
                     ) -> tuple[list[ChannelFormula], float, float, SourceData | None]:
    """(channels, sample rate, duration in ms, data() source) to edit a .npz file.

    A file saved by this editor gives back its formulas. Any other AWG file (e.g.
    one made by a script) is checked with load_awg_npz and every channel becomes
    data(n) - its own samples - which can then be changed or replaced.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        if "formulas" in files:
            formulas = [str(f) for f in data["formulas"]]
            pieces = [[Segment(f)] for f in formulas]
            if "segments" in files:
                try:
                    pieces = segments_from_json(str(data["segments"]))
                except ValueError:
                    pass
            ranges = data["ranges"] if "ranges" in files else [AwgRange.HIGH] * N_CHANNELS
            rate = float(data["sample_rate_hz"])
            duration = (float(data["duration_ms"]) if "duration_ms" in files
                        else len(data["currents_A"]) / rate * 1000)
            source = None
            if "data_currents_A" in files:
                source = SourceData(np.asarray(data["data_currents_A"], float) * 1000,
                                    float(data["data_sample_rate_hz"]), path.name)
            return [ChannelFormula(p, AwgRange(int(r))) for p, r in zip(pieces, ranges)], rate, duration, source
    waveform = load_awg_npz(path, max_sample_rate_hz, max_amplitude_A)
    source = SourceData(waveform.currents_A * 1000, waveform.sample_rate_hz, path.name)
    channels = [ChannelFormula.single(f"data({n})" if np.any(waveform.currents_A[:, n - 1]) else "", r)
                for n, r in zip(range(1, N_CHANNELS + 1), waveform.ranges)]
    return channels, waveform.sample_rate_hz, waveform.duration_s * 1000, source
