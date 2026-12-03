"""Colours of the 3D view: a built-in colour map, the user's own gradient or a colour chosen
for every transient."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap, is_color_like, to_hex, to_rgb, to_rgba_array

MAPS = ("turbo", "viridis", "plasma", "jet")
GRADIENT = "gradient"
PER_TRANSIENT = "per transient"
CHOICES = MAPS + (GRADIENT, PER_TRANSIENT)
DEFAULT_STOPS = ("#3fd0ff", "#7dff6b", "#ffd23f")
PALETTE = ("#4dabf7", "#ff922b", "#51cf66", "#ff6b6b", "#cc5de8",
           "#ffd43b", "#22d3ee", "#f783ac", "#a9e34b", "#9775fa")
MIN_CONTRAST = 3.5
LIFT_STEPS = 20
DARK_RANGES = {"turbo": (0.12, 0.88), "viridis": (0.4, 1.0), "plasma": (0.4, 1.0), "jet": (0.22, 0.85)}
LIGHT_RANGES = {"turbo": (0.08, 0.92), "viridis": (0.0, 0.7), "plasma": (0.0, 0.7), "jet": (0.1, 0.9)}

Scale = Callable[[np.ndarray], np.ndarray]


def valid(colour: object, default: str) -> str:
    """A saved colour as "#rrggbb", or the default when it is not a colour."""
    return to_hex(colour) if isinstance(colour, str) and is_color_like(colour) else default


def default_colour(number: int) -> str:
    return PALETTE[(number - 1) % len(PALETTE)]


def scale(choice: str, stops: Sequence[str]) -> Scale | None:
    """Positions 0..1 to RGBA; None when every transient has its own colour."""
    if choice == PER_TRANSIENT:
        return None
    if choice == GRADIENT:
        return LinearSegmentedColormap.from_list(GRADIENT, list(stops))
    return colormaps[choice if choice in MAPS else MAPS[0]]


def _luminance(rgb: np.ndarray) -> np.ndarray:
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return linear @ np.array([0.2126, 0.7152, 0.0722])


def readable(colours: np.ndarray, background) -> np.ndarray:
    """Mix the colours that hardly differ from the background with white (on a dark one) or
    black (on a light one) just enough to be seen."""
    back = float(_luminance(np.asarray(to_rgb(background))))
    target = 1.0 if back < 0.5 else 0.0
    shares = np.linspace(0.0, 1.0, LIFT_STEPS + 1)[:, None, None]
    mixed = colours[None, :, :3] * (1 - shares) + target * shares
    light = _luminance(mixed)
    contrast = (np.maximum(light, back) + 0.05) / (np.minimum(light, back) + 0.05)
    enough = contrast >= MIN_CONTRAST
    step = np.where(enough.any(axis=0), enough.argmax(axis=0), LIFT_STEPS)
    result = colours.copy()
    result[:, :3] = mixed[step, np.arange(len(colours))]
    return result


def trace_colours(numbers: Sequence[int], choice: str, stops: Sequence[str], chosen: dict[str, str],
                  background) -> np.ndarray:
    """One RGBA colour per transient, for lines and waterfall. The user's own colours are
    kept as they are; those of the built-in maps are made readable on the background."""
    if choice == PER_TRANSIENT:
        return to_rgba_array([chosen.get(str(n), default_colour(n)) for n in numbers])
    first, last = numbers[0], numbers[-1]
    positions = (np.asarray(numbers) - first) / max(last - first, 1)
    if choice == GRADIENT:
        return np.asarray(scale(choice, stops)(positions))
    dark = float(_luminance(np.asarray(to_rgb(background)))) < 0.5
    low, high = (DARK_RANGES if dark else LIGHT_RANGES).get(choice, (0.0, 1.0))
    return readable(np.asarray(scale(choice, stops)(low + (high - low) * positions)), background)


def along_numbers(numbers: Sequence[int], colours: np.ndarray, steps: int) -> np.ndarray:
    """`steps` colours from the first to the last transient number (for a colour bar)."""
    positions = np.linspace(numbers[0], numbers[-1], steps)
    nearest = np.searchsorted((np.asarray(numbers[:-1]) + np.asarray(numbers[1:])) / 2, positions)
    return colours[nearest]
