"""Plots AWG signals from an .npz file."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure, SubFigure

from zulf_nmr.hardware.awg import RANGE_FULL_SCALE_A, AwgRange, AwgWaveform, load_awg_npz
from zulf_nmr.utils.visualization import plot_style

_Y_MARGIN = 0.1
MARKER_SAMPLES = 80
IDEAL_DRAW_BINS = 2000


def _y_range(values_mA, full_scale_mA: float, include_zero: bool = True) -> tuple[float, float]:
    """Y axis of one channel: fitted to the values in view with a margin around; 0 is shown
    too when include_zero. A channel that is all zero gets the standard scale, its range's
    full scale."""
    low, high = float(values_mA.min()), float(values_mA.max())
    if include_zero:
        low, high = min(low, 0.0), max(high, 0.0)
    if high - low == 0:
        if low == 0:
            return -1.1 * full_scale_mA, 1.1 * full_scale_mA
        return low - _Y_MARGIN * abs(low), high + _Y_MARGIN * abs(high)
    margin = _Y_MARGIN * (high - low)
    return low - margin, high + margin


def _in_view(ax, t_ms: np.ndarray) -> slice:
    """The samples to be seen in the x range of the axis, with the one before it (its value
    is held into the view)."""
    low, high = sorted(ax.get_xlim())
    first = max(int(np.searchsorted(t_ms, low, "right")) - 1, 0)
    return slice(first, max(int(np.searchsorted(t_ms, high, "right")), first + 1))


def _show_samples(ax, dots, t_ms: np.ndarray) -> None:
    """Dots on the samples only when few of them are in view."""
    low, high = sorted(ax.get_xlim())
    in_view = int(np.searchsorted(t_ms, high, "right") - np.searchsorted(t_ms, low, "left"))
    dots.set_visible(in_view <= MARKER_SAMPLES)


def _show_ideal(ax, line, t_ms: np.ndarray, values_mA: np.ndarray) -> None:
    """Give the ideal curve the points in view: all of them when there are few, else the
    lowest and highest of every bin, so zooming in shows the full detail."""
    low, high = sorted(ax.get_xlim())
    first = max(int(np.searchsorted(t_ms, low)) - 1, 0)
    last = int(np.searchsorted(t_ms, high, "right")) + 1
    t, values = t_ms[first:last], values_mA[first:last]
    if len(t) > 2 * IDEAL_DRAW_BINS:
        starts = np.arange(0, len(t), len(t) // IDEAL_DRAW_BINS)
        lows, highs = np.minimum.reduceat(values, starts), np.maximum.reduceat(values, starts)
        t, values = np.repeat(t[starts], 2), np.column_stack([lows, highs]).ravel()
    line.set_data(t, values)


def plot_awg(
    waveform: AwgWaveform,
    fig: Figure | SubFigure | None = None,
    acquisition: tuple[float, float, tuple[int, ...]] | None = None,
    show_title: bool = True,
    ideal: list[tuple[np.ndarray, np.ndarray] | None] | None = None,
    show_ideal: bool = True,
) -> Figure | SubFigure:
    """Draw one row per AWG channel: current in mA versus time in ms after :AWG:RUN.

    The y range of every row fits the values in view, and follows when the time axis is
    zoomed or moved (the ideal curve counts only while it is shown). acquisition = (start_ms, end_ms, ADC
    channels) is drawn as a bar in a strip above the channels and as dashed lines at
    its start and end; the time axis shows the whole waveform and the start of the
    acquisition (zoom out to see a longer acquisition to its end). show_title=False
    leaves out the title (for a panel that shows it itself).

    The curves are drawn as the AWG outputs them: every sample is held until the next
    one (steps), the last one until the end of the sequence. When at most
    MARKER_SAMPLES samples are in view, dots mark the samples themselves.

    ideal gives per channel (times in s, values in mA) of the signal before sampling (or
    None); it is drawn as a thin line over the samples when show_ideal is true. The
    returned figure gets set_ideal_visible(bool) to show or hide that line later; the y
    axes then fit again.
    """
    if fig is None:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(11, 7))
    n = len(waveform.ranges)
    if acquisition is None:
        axes = fig.subplots(n, 1, sharex=True)
    else:
        strip, *axes = fig.subplots(n + 1, 1, sharex=True, height_ratios=[0.3] + [1] * n)
    t_ms = waveform.time_s() * 1000
    awg_end = waveform.duration_s * 1000
    view_end = awg_end
    if acquisition is not None:
        view_end = max(awg_end, min(acquisition[1], acquisition[0] + 0.25 * awg_end))

    acquisition_colour = plot_style.CATEGORY_COLOURS["Acquisition"]
    visible = {"ideal": show_ideal}
    channels: list[tuple] = []
    for ch, (ax, range_) in enumerate(zip(axes, waveform.ranges), start=1):
        colour = plot_style.series(ch - 1)
        full_scale_mA = RANGE_FULL_SCALE_A[range_] * 1000
        values_mA = waveform.currents_A[:, ch - 1] * 1000
        (steps,) = ax.plot(np.append(t_ms, awg_end), np.append(values_mA, values_mA[-1:]),
                           drawstyle="steps-post", color=colour, linewidth=1.4, antialiased=True,
                           label="samples (AWG output)")
        smooth, ideal_ms, ideal_mA = None, None, None
        if ideal is not None and ideal[ch - 1] is not None:
            ideal_ms, ideal_mA = ideal[ch - 1][0] * 1000, ideal[ch - 1][1]
            (smooth,) = ax.plot([], [], color=plot_style.TEXT, linewidth=0.8, alpha=0.7, label="ideal",
                              visible=show_ideal)
        (dots,) = ax.plot(t_ms, values_mA, "o", color=colour, markersize=4, visible=False)
        ax.callbacks.connect("xlim_changed", lambda ax_, d=dots: _show_samples(ax_, d, t_ms))
        channels.append((ax, steps, smooth, t_ms, values_mA, ideal_ms, ideal_mA, full_scale_mA, awg_end))
        ax.axhline(0, color=plot_style.GUIDE, linewidth=0.8, zorder=0)
        range_name = "LOW" if range_ == AwgRange.LOW else "HIGH"
        ax.set_ylabel(f"CH{ch} (mA)\n{range_name} ±{full_scale_mA:g}", fontsize=9, rotation=0, ha="right",
                      va="center", labelpad=8)
        ax.grid(linestyle="--", alpha=0.4)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    if acquisition is not None:
        start, end, channels = acquisition
        strip.broken_barh([(start, end - start)], (0.2, 0.6), facecolors=acquisition_colour, alpha=0.35,
                          edgecolors=acquisition_colour, linewidth=1.0)
        strip.set_ylim(0, 1)
        strip.set_yticks([])
        strip.tick_params(axis="x", bottom=False)
        for side in ("top", "right", "left"):
            strip.spines[side].set_visible(False)
        strip.set_title(f"Acquisition CH {', '.join(map(str, channels))}: {start:g} – {end:g} ms",
                        loc="left", fontsize=8, color=acquisition_colour, fontweight="bold", pad=2)
        for ax in axes:
            ax.axvline(start, color=acquisition_colour, linewidth=1.0, linestyle="--", zorder=1)
            ax.axvline(end, color=acquisition_colour, linewidth=1.0, linestyle="--", zorder=1)

    def fit(channel: tuple) -> None:
        ax, _steps, smooth, t_ms, values_mA, ideal_ms, ideal_mA, full_scale_mA, end_ms = channel
        shown = values_mA[_in_view(ax, t_ms)]
        if smooth is not None and visible["ideal"]:
            _show_ideal(ax, smooth, ideal_ms, ideal_mA)
            near = ideal_mA[_in_view(ax, ideal_ms)]
            shown = np.concatenate([shown, [near.min(), near.max()]])
        low, high = sorted(ax.get_xlim())
        ax.set_ylim(*_y_range(shown, full_scale_mA, include_zero=low <= 0 and high >= end_ms))

    def set_ideal_visible(show: bool) -> None:
        visible["ideal"] = show
        for channel in channels:
            ax, steps, smooth = channel[:3]
            if smooth is None:
                continue
            smooth.set_visible(show)
            ax.legend(handles=[steps, smooth] if show else [], loc="upper right", fontsize=7, ncol=2)
            fit(channel)
        fig.canvas.draw_idle()

    for channel in channels:
        channel[0].callbacks.connect("xlim_changed", lambda _ax, c=channel: fit(c))
    fig.set_ideal_visible = set_ideal_visible
    axes[-1].set_xlim(-0.02 * view_end, view_end * 1.02)
    for ax in axes:
        ax.callbacks.process("xlim_changed", ax)
    for channel in channels:
        if channel[2] is not None:
            channel[0].legend(handles=[channel[1], channel[2]] if show_ideal else [], loc="upper right",
                              fontsize=7, ncol=2)
    axes[-1].set_xlabel("Time after :AWG:RUN (ms)", fontweight="bold")
    name = waveform.source_path.name if waveform.source_path else "AWG sequence"
    if show_title:
        fig.suptitle(
            f"AWG sequence — {name}  ({waveform.n_samples} samples, "
            f"{waveform.sample_rate_hz:g} Hz, {waveform.duration_s * 1000:g} ms)",
            fontweight="bold",
        )
    if isinstance(fig, Figure) and fig.get_layout_engine() is None:
        fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot the channels of an AWG sequence .npz file.")
    parser.add_argument("file", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="save to file instead of showing a window")
    args = parser.parse_args(argv)
    plot_style.apply()
    fig = plot_awg(load_awg_npz(args.file))
    if args.output:
        fig.savefig(args.output, dpi=150, bbox_inches="tight")
    else:
        import matplotlib.pyplot as plt

        plt.show()


if __name__ == "__main__":
    main()
