"""Series of experiment files that differ in one parameter (a sweep).

The values of a sweep are typed as a list or made by a linear or logarithmic sweep
(start, end, number of points). A parameter of an experiment file is one number or text
of its JSON, or one argument of the command of an event (e.g. the current of
":SHIM:CURRent 1, 10.5"). Every file of a series is a copy of the source file in which
only the value of that parameter is different (a relative path to the AWG file is
written again for the folder of the copy, so it keeps pointing to the same file).
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

MAX_VALUES = 1000
CONFIRM_ABOVE = 100
NUMBER = "number"
TEXT = "text"
PATH = "path"
LIST, LINEAR, LOGARITHMIC = "List", "Linear", "Logarithmic"
MODES = (LIST, LINEAR, LOGARITHMIC)

_SEPARATORS = re.compile(r"[;\s]+|,(?=\s)")
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9.+\-]+")


def format_number(value: float) -> str:
    """A number as short text: 5.0 is "5", 0.1 + 0.2 is "0.3"."""
    return f"{float(value):.10g}"


def split_list(text: str) -> list[str]:
    """The items of a typed list. Separators: new line, semicolon, space and a comma followed
    by a space; a comma between digits is a decimal comma ("0,5" is 0.5)."""
    return [item for item in _SEPARATORS.split(text.strip()) if item]


def parse_numbers(text: str) -> list[float]:
    """The numbers of a typed list; raises ValueError naming the first item that is none."""
    numbers = []
    for item in split_list(text):
        try:
            value = float(item.replace(",", "."))
        except ValueError:
            raise ValueError(f"{item!r} is not a number") from None
        if not math.isfinite(value):
            raise ValueError(f"{item!r} is not a finite number")
        numbers.append(value)
    return numbers


def linear(start: float, stop: float, count: int) -> list[float]:
    """count values from start to stop, equally spaced."""
    _check_count(count)
    return [float(v) for v in np.linspace(start, stop, count)]


def logarithmic(start: float, stop: float, count: int) -> list[float]:
    """count values from start to stop, equal ratio between neighbours (both must be > 0)."""
    _check_count(count)
    if start <= 0 or stop <= 0:
        raise ValueError("a logarithmic sweep needs a start and an end above 0")
    return [float(v) for v in np.geomspace(start, stop, count)]


def _check_count(count: int) -> None:
    if count < 1:
        raise ValueError("the number of points must be at least 1")
    if count > MAX_VALUES:
        raise ValueError(f"at most {MAX_VALUES} values")


def safe_text(text: str) -> str:
    """text as a part of a file name."""
    return _UNSAFE_NAME_CHARS.sub("_", text).strip("_.") or "value"


def series_names(stem: str, labels: list[str], suffix: str, tag: str = "") -> list[str]:
    """File names of a series: stem, [tag,] the number of the file (so they sort in the order
    of the sweep), the value."""
    width = max(2, len(str(len(labels))))
    middle = f"_{safe_text(tag)}" if tag else ""
    return [f"{stem}{middle}_{i:0{width}d}_{safe_text(label)}{suffix}" for i, label in enumerate(labels, start=1)]


@dataclass(frozen=True)
class Parameter:
    """One value of an experiment file that can be swept."""

    label: str
    kind: str
    current: str
    apply: Callable[[dict[str, Any], str], None]

    def __str__(self) -> str:
        return self.label


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _number_value(original: object, text: str) -> int | float:
    value = float(text.replace(",", "."))
    if not math.isfinite(value):
        raise ValueError(f"{text!r} is not a finite number")
    return int(value) if isinstance(original, int) and value.is_integer() else value


def _setter(keys: tuple[str, ...], numeric: bool) -> Callable[[dict[str, Any], str], None]:
    def apply(data: dict[str, Any], text: str) -> None:
        holder = data
        for key in keys[:-1]:
            holder = holder[key]
        holder[keys[-1]] = _number_value(holder[keys[-1]], text) if numeric else text
    return apply


def _argument_parts(action: str) -> tuple[str, list[str]]:
    """(header with its space, the raw text of every argument) of a command; an argument keeps
    the spaces around it."""
    header, space, rest = action.partition(" ")
    if not rest.strip():
        return action, []
    return header + space, rest.split(",")


def _argument_setter(index: int, argument: int, numeric: bool) -> Callable[[dict[str, Any], str], None]:
    def apply(data: dict[str, Any], text: str) -> None:
        event = data["events"][index]
        head, parts = _argument_parts(event["action"])
        old = parts[argument]
        lead = old[:len(old) - len(old.lstrip())]
        trail = old[len(old.rstrip()):]
        parts[argument] = lead + (format_number(float(text.replace(",", "."))) if numeric else text) + trail
        event["action"] = head + ",".join(parts)
    return apply


def list_parameters(data: dict[str, Any]) -> list[Parameter]:
    """Everything of an experiment file that can be swept: its numbers, the AWG file and the
    arguments (and the time) of every event."""
    found: list[Parameter] = []

    def walk(node: dict[str, Any], keys: tuple[str, ...]) -> None:
        for key, value in node.items():
            path = (*keys, key)
            name = ".".join(path)
            if key == "events" and not keys:
                continue
            if isinstance(value, dict):
                walk(value, path)
            elif _is_number(value):
                found.append(Parameter(name, NUMBER, format_number(value), _setter(path, True)))
            elif path == ("awg_sequence", "file_path") and isinstance(value, str):
                found.append(Parameter(f"{name} (AWG sequence file)", PATH, value, _setter(path, False)))

    walk(data, ())
    events = data.get("events")
    for index, event in enumerate(events if isinstance(events, list) else []):
        if not isinstance(event, dict):
            continue
        where = f"event {index + 1} ({event.get('time_ms', '?')} ms)"
        if _is_number(event.get("time_ms")):
            found.append(Parameter(f"{where}: time", NUMBER, format_number(event["time_ms"]),
                                   _event_time_setter(index)))
        action = event.get("action")
        if not isinstance(action, str):
            continue
        header, parts = _argument_parts(action)
        command = header.strip()
        for argument, part in enumerate(parts):
            text = part.strip()
            try:
                float(text)
                numeric = True
            except ValueError:
                numeric = False
            found.append(Parameter(f"{where}: {command} argument {argument + 1} = {text}",
                                   NUMBER if numeric else TEXT, text, _argument_setter(index, argument, numeric)))
    return found


def _event_time_setter(index: int) -> Callable[[dict[str, Any], str], None]:
    def apply(data: dict[str, Any], text: str) -> None:
        event = data["events"][index]
        event["time_ms"] = _number_value(event["time_ms"], text)
    return apply


def relative_path(path: str | Path, from_dir: Path, to_dir: Path) -> str:
    """A file, given relative to from_dir (or absolute), as text relative to to_dir; absolute
    when there is no relative path (another drive)."""
    absolute = Path(path) if Path(path).is_absolute() else (from_dir / path)
    try:
        return os.path.relpath(absolute.resolve(), to_dir.resolve()).replace("\\", "/")
    except ValueError:
        return str(absolute)


def make_file(data: dict[str, Any], parameter: Parameter, value: str, source_dir: Path, target_dir: Path,
              name_suffix: str = "") -> dict[str, Any]:
    """A copy of an experiment file's data with the value of the parameter changed. A
    path (the AWG file) is given for the folder of the new file; with name_suffix the
    experiment name ends with it."""
    result = copy.deepcopy(data)
    awg = result.get("awg_sequence")
    if isinstance(awg, dict) and isinstance(awg.get("file_path"), str):
        awg["file_path"] = relative_path(awg["file_path"], source_dir, target_dir)
    parameter.apply(result, relative_path(value, source_dir, target_dir) if parameter.kind == PATH else value)
    if name_suffix and isinstance(result.get("experiment_name"), str):
        result["experiment_name"] += f"_{safe_text(name_suffix)}"
    return result


def load_json(path: str | Path) -> dict[str, Any]:
    """A JSON file whose top level is an object; raises ValueError (with the reason) if not."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except OSError as e:
        raise ValueError(e.strerror or str(e)) from None
    except json.JSONDecodeError as e:
        raise ValueError(f"not valid JSON ({e})") from None
    if not isinstance(data, dict):
        raise ValueError("the top level is not a JSON object")
    return data


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
