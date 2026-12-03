"""3D view of the single transients of one set, drawn by the graphics card (vispy/OpenGL):
every transient lies at its own depth. By default neighbouring transients are joined into
one surface coloured by the value; they can also be shown as separate lines or as a waterfall
of filled traces, one colour per transient. The colours come from a colour map, a gradient of
the user's or are chosen for every transient. Dragging turns the plot and the wheel zooms it (so do
the buttons beside it); dragging the numbers of the x or y (value) axis cuts out a part of
it, as on the 2D plots."""

from __future__ import annotations

import logging
import math
import tkinter as tk
from tkinter import filedialog, ttk
from typing import Callable

import numpy as np
from matplotlib.colors import to_hex
from PIL import Image, ImageTk

from zulf_nmr.core.errors import english_error
from zulf_nmr.gui import theme, trace_colours, user_settings, vtk_viewer
from zulf_nmr.gui.busy import busy
from zulf_nmr.gui.colour_dialog import ColourDialog
from zulf_nmr.gui.round_button import RoundButton
from zulf_nmr.gui.tooltip import Tooltip
from zulf_nmr.utils.visualization import plot_style
from zulf_nmr.utils.visualization.results_plotter import spectrum

log = logging.getLogger(__name__)

MAX_POINTS = 2_000_000
MODES = ("Signal", "Spectrum")
STYLES = ("Surface", "Lines", "Waterfall")
SETTINGS = "view3d"
TURN_STEP_DEG = 25.0
ZOOM_STEP = 1.2
DRAG_PIXELS_PER_E = 160.0
CURSORS = {"x": "sb_h_double_arrow", "y": "sb_v_double_arrow"}
COLOUR_BAR_PX = (14, 160)


def envelope(x: np.ndarray, y: np.ndarray, points: int) -> tuple[np.ndarray, np.ndarray]:
    """At most about `points` points of a line keeping its shape: the lowest and the
    highest value of every bin."""
    n = len(x)
    if n <= points:
        return x, y
    starts = np.linspace(0, n, max(points // 2, 1), endpoint=False).astype(int)
    lows, highs = np.minimum.reduceat(y, starts), np.maximum.reduceat(y, starts)
    return np.repeat(x[starts], 2), np.column_stack([lows, highs]).ravel()


def peaks(x: np.ndarray, y: np.ndarray, points: int) -> tuple[np.ndarray, np.ndarray]:
    """At most `points` points of a line, one per bin: the value farthest from zero. Traces
    of equal length keep a common x grid, which a surface needs."""
    n = len(x)
    if n <= points:
        return x, y
    starts = np.linspace(0, n, points, endpoint=False).astype(int)
    lows, highs = np.minimum.reduceat(y, starts), np.maximum.reduceat(y, starts)
    return x[starts], np.where(highs >= -lows, highs, lows)


def _number(text: str) -> float | None:
    try:
        value = float(text.strip().replace(",", "."))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


class ThreeDView(ttk.Frame):
    """A tab with the 3D plot of one set's transients; "Draw" reads them again (also those
    that arrived since).

    "Transients" (from - to, by number) and "Points" follow the data (all transients of
    the set, all samples or frequencies in the range) until the user types a number;
    "Auto" makes them follow again. One transient is shown from the front, as a 2D plot."""

    def __init__(self, parent: tk.Misc, transients: Callable[[], list[tuple[int, np.ndarray]]],
                 sample_rate_hz: float, channels: tuple[int, ...], start_s: float, title: str) -> None:
        super().__init__(parent, padding=(0, 10, 0, 0))
        self._transients = transients
        self._rate = sample_rate_hz
        self._channel_numbers = channels
        self._start_s = start_s
        self._channel = tk.StringVar(value=f"CH{channels[0]}")
        self._mode = tk.StringVar(value=MODES[0])
        self._style = tk.StringVar(value=STYLES[0])
        self._load_colours()
        self._from = tk.StringVar()
        self._to = tk.StringVar()
        self._first = tk.StringVar()
        self._last = tk.StringVar()
        self._points = tk.StringVar()
        self._auto = True
        self._filling = False
        self._x_range: tuple[float, float] = (0.0, 1.0)
        self._y_range: tuple[float, float] | None = None
        self._y_extent: tuple[float, float] = (0.0, 1.0)
        self._y_shown: tuple[float, float] = (0.0, 1.0)
        self._drag: tuple | None = None
        self._single = False
        self._shown: tuple | None = None
        self._scene = None
        self._build_controls(title)
        self._build_plot()
        self._mode_changed()

    def _load_colours(self) -> None:
        saved = user_settings.load_section(SETTINGS)
        choice = user_settings.text(saved, "colours", trace_colours.CHOICES[0])
        self._colours = tk.StringVar(value=choice if choice in trace_colours.CHOICES else trace_colours.CHOICES[0])
        stops = saved.get("gradient")
        stops = stops if isinstance(stops, list) and len(stops) == 3 else trace_colours.DEFAULT_STOPS
        self._stops = [trace_colours.valid(c, d) for c, d in zip(stops, trace_colours.DEFAULT_STOPS)]
        chosen = saved.get("transients")
        self._chosen = {k: to_hex(v) for k, v in chosen.items() if trace_colours.valid(v, "")} \
            if isinstance(chosen, dict) else {}

    def _save_colours(self) -> None:
        user_settings.save_section(SETTINGS, {"colours": self._colours.get(), "gradient": self._stops,
                                              "transients": self._chosen})

    def _edit_colours(self) -> None:
        """Choose own colours; a built-in map selected now gives way to the gradient."""
        if self._colours.get() not in (trace_colours.GRADIENT, trace_colours.PER_TRANSIENT):
            self._colours.set(trace_colours.GRADIENT)
        numbers = self._shown[0] if self._shown else []
        ColourDialog(self, self._colours.get(), numbers, self._stops, self._chosen, self._colours_changed)

    def _colours_changed(self) -> None:
        self._save_colours()
        self.draw()

    def _build_controls(self, title: str) -> None:
        bar = theme.card(self, padding=10)
        bar.pack(side="top", fill="x")
        top = ttk.Frame(bar.body, style="Card.TFrame")
        top.pack(side="top", fill="x")
        ttk.Label(top, text=title, style="Card.TLabel", font=theme.mono(10, "bold")).pack(side="left")
        ttk.Button(top, text="Draw", style="Accent.TButton", command=self.draw).pack(side="right")
        ttk.Button(top, text="Save image…", style="Small.TButton", command=self._save_image).pack(side="right",
                                                                                                 padx=(0, 8))
        vtk_button = ttk.Button(top, text="Open in VTK window", style="Small.TButton", command=self._open_vtk)
        vtk_button.pack(side="right", padx=(0, 8))
        Tooltip(vtk_button, "The traces shown here in a separate window drawn by VTK")
        controls = ttk.Frame(bar.body, style="Card.TFrame")
        controls.pack(side="top", fill="x", pady=(8, 0))
        channels = [f"CH{c}" for c in self._channel_numbers]
        for label, var, values, width in (("Channel", self._channel, channels, 6),
                                          ("Show", self._mode, MODES, 9), ("Plot", self._style, STYLES, 9),
                                          ("Colours", self._colours, trace_colours.CHOICES, 12)):
            theme.caption(controls, label).pack(side="left")
            ttk.Combobox(controls, textvariable=var, values=list(values), state="readonly", width=width,
                         font=theme.mono(9)).pack(side="left", padx=(4, 14))
        edit = ttk.Button(controls, text="Edit colours…", style="Small.TButton", command=self._edit_colours)
        edit.pack(side="left", padx=(0, 14))
        Tooltip(edit, "Your own gradient, or with \"per transient\" a colour for each transient")
        self._range_label = theme.caption(controls, "")
        self._range_label.pack(side="left")
        for var in (self._from, self._to):
            entry = ttk.Entry(controls, textvariable=var, width=8, font=theme.mono(9))
            entry.pack(side="left", padx=(4, 2))
            entry.bind("<Return>", lambda _e: self.draw())
        theme.caption(controls, "Transients").pack(side="left", padx=(12, 0))
        for var in (self._first, self._last):
            entry = ttk.Entry(controls, textvariable=var, width=5, font=theme.mono(9))
            entry.pack(side="left", padx=(4, 2))
            entry.bind("<Return>", lambda _e: self.draw())
        self._of_transients = ttk.Label(controls, text="", style="Card.TLabel", foreground=theme.MUTED,
                                        font=theme.mono(8))
        self._of_transients.pack(side="left", padx=(0, 12))
        theme.caption(controls, "Points").pack(side="left")
        points = ttk.Entry(controls, textvariable=self._points, width=7, font=theme.mono(9))
        points.pack(side="left", padx=(4, 2))
        points.bind("<Return>", lambda _e: self.draw())
        self._of_points = ttk.Label(controls, text="", style="Card.TLabel", foreground=theme.MUTED,
                                    font=theme.mono(8))
        self._of_points.pack(side="left", padx=(0, 8))
        auto = ttk.Button(controls, text="Auto", style="Small.TButton", command=self._set_auto)
        auto.pack(side="left")
        Tooltip(auto, "The whole range, all transients of the set and all points")
        self._field_traces = [(var, var.trace_add("write", lambda *_: self._typed()))
                              for var in (self._first, self._last, self._points)]
        self._field_traces += [(var, var.trace_add("write", lambda *_: self.draw()))
                               for var in (self._style,)]
        self._field_traces.append((self._channel,
                                   self._channel.trace_add("write", lambda *_: self._channel_changed())))
        self._field_traces.append((self._colours,
                                   self._colours.trace_add("write", lambda *_: self._colours_changed())))
        self._field_traces.append((self._mode, self._mode.trace_add("write", lambda *_: self._mode_changed())))

    def _build_plot(self) -> None:
        plot = theme.card(self, padding=8)
        plot.pack(side="top", fill="both", expand=True, pady=(10, 0))
        self._info = ttk.Label(plot.body, text="", style="Card.TLabel", foreground=theme.MUTED, font=theme.mono(9))
        self._info.pack(side="top", anchor="w")
        side = ttk.Frame(plot.body, style="Card.TFrame")
        side.pack(side="right", fill="y", padx=(8, 0))
        self._turn_buttons = self._build_turn_buttons(side)
        self._build_colour_bar(side)
        try:
            from zulf_nmr.gui.scene_3d import TraceScene

            self._scene = TraceScene(plot.body)
        except Exception as e:
            log.exception("Cannot start the 3D view")
            ttk.Label(plot.body, style="Card.TLabel", foreground=theme.DANGER, wraplength=700,
                      text=f"The 3D view needs OpenGL, which could not be started: {english_error(e)}"
                      ).pack(side="top", expand=True)
            return
        self._scene.widget.pack(side="top", fill="both", expand=True)
        events = self._scene.canvas.events
        events.mouse_press.connect(self._press, position="first")
        events.mouse_move.connect(self._motion, position="first")
        events.mouse_release.connect(self._release, position="first")

    def _build_turn_buttons(self, parent: tk.Misc) -> list[RoundButton]:
        """Arrows that turn the view by TURN_STEP_DEG, one back to the start view, zoom."""
        cross = ttk.Frame(parent, style="Card.TFrame")
        cross.pack(side="top", expand=True)
        buttons = []
        for text, row, col, step, tip in (("up", 0, 1, (TURN_STEP_DEG, 0.0), "Turn up"),
                                          ("left", 1, 0, (0.0, -TURN_STEP_DEG), "Turn left"),
                                          ("⟲", 1, 1, None, "Start view and size"),
                                          ("right", 1, 2, (0.0, TURN_STEP_DEG), "Turn right"),
                                          ("down", 2, 1, (-TURN_STEP_DEG, 0.0), "Turn down")):
            button = RoundButton(cross, text, command=lambda s=step: self.turn(s))
            button.grid(row=row, column=col, padx=2, pady=2)
            Tooltip(button, f"{tip} (or drag the plot)" if step else tip)
            buttons.append(button)
        for text, col, factor, tip in (("minus", 0, 1 / ZOOM_STEP, "Zoom out"), ("plus", 2, ZOOM_STEP, "Zoom in")):
            button = RoundButton(cross, text, command=lambda f=factor: self.zoom(f))
            button.grid(row=3, column=col, padx=2, pady=(10, 2))
            Tooltip(button, f"{tip} (or the mouse wheel)")
            buttons.append(button)
        return buttons

    def _build_colour_bar(self, parent: tk.Misc) -> None:
        box = ttk.Frame(parent, style="Card.TFrame")
        box.pack(side="top", expand=True)
        self._bar_caption = theme.caption(box, "")
        self._bar_caption.pack(side="top")
        self._bar_last = ttk.Label(box, text="", style="Card.TLabel", font=theme.mono(8))
        self._bar_last.pack(side="top")
        self._bar = ttk.Label(box, style="Card.TLabel")
        self._bar.pack(side="top")
        self._bar_first = ttk.Label(box, text="", style="Card.TLabel", font=theme.mono(8))
        self._bar_first.pack(side="top")

    def _show_colour_bar(self, caption: str, first: str, last: str, column: np.ndarray) -> None:
        """column: the colours of the bar from the bottom up."""
        width = COLOUR_BAR_PX[0]
        column = column[::-1]
        pixels = np.repeat((column[:, None, :3] * 255).astype(np.uint8), width, axis=1)
        self._bar_image = ImageTk.PhotoImage(Image.fromarray(pixels), master=self)
        self._bar.config(image=self._bar_image)
        self._bar_caption.config(text=caption)
        self._bar_first.config(text=first)
        self._bar_last.config(text=last)

    def turn(self, step: tuple[float, float] | None) -> None:
        """Turn the plot by (elevation, azimuth) degrees; None goes back to the start view."""
        if self._scene is None:
            return
        if step is None:
            self._scene.start_view(front=self._single)
        else:
            self._scene.turn(*step)

    def zoom(self, factor: float) -> None:
        if self._scene is not None:
            self._scene.zoom(factor)

    def destroy(self) -> None:
        """Remove the traces of the fields first: they belong to the main window's Tcl
        interpreter and would keep this tab, with its data, in memory."""
        for var, name in self._field_traces:
            try:
                var.trace_remove("write", name)
            except tk.TclError:
                pass
        self._field_traces = []
        if self._scene is not None:
            self._scene.close()
            self._scene = None
        super().destroy()

    def restyle(self) -> None:
        self.draw()

    def _typed(self) -> None:
        if not self._filling:
            self._auto = False

    def _set_auto(self) -> None:
        self._auto = True
        self._y_range = None
        self._from.set("")
        self._to.set("")
        self.draw()

    def _set_fields(self, first: int, last: int, points: int) -> None:
        self._filling = True
        self._first.set(str(first))
        self._last.set(str(last))
        self._points.set(str(points))
        self._filling = False

    def _channel_changed(self) -> None:
        self._y_range = None
        self.draw()

    def _mode_changed(self) -> None:
        self._y_range = None
        self._range_label.config(text="Time (s)" if self._mode.get() == "Signal" else "Frequency (Hz)")
        self._from.set("")
        self._to.set("")
        self.draw()

    def _extent(self, samples: int) -> tuple[float, float]:
        """The whole x range of the data: the recording, or 0 to half the sample rate."""
        if self._mode.get() == "Signal":
            return self._start_s, self._start_s + max(samples - 1, 1) / self._rate
        return 0.0, self._rate / 2

    def _trace(self, data: np.ndarray, column: int, x_range: tuple[float, float]
               ) -> tuple[np.ndarray, np.ndarray]:
        """(x, values) of one transient within x_range."""
        values = data.reshape(-1, 1) if data.ndim == 1 else data
        if self._mode.get() == "Signal":
            first = max(int(math.ceil((x_range[0] - self._start_s) * self._rate - 1e-6)), 0)
            last = min(int((x_range[1] - self._start_s) * self._rate + 1e-6) + 1, len(values))
            x = self._start_s + np.arange(first, max(last, first)) / self._rate
            return x, values[first:max(last, first), column].astype(float)
        frequencies, amplitudes = spectrum(values[:, column], self._rate)
        keep = (frequencies >= x_range[0]) & (frequencies <= x_range[1])
        return frequencies[keep], amplitudes[keep, 0]

    def draw(self) -> None:
        """Read the transients and draw those in the chosen range."""
        if self._scene is None:
            return
        if self._drag is not None:
            self._build()
            return
        with busy(self, "Drawing the 3D plot…"):
            self._build()

    def _build(self) -> None:
        from zulf_nmr.gui.scene_3d import Traces

        transients = self._transients()
        if not transients:
            self._of_transients.config(text="of none")
            return self._message("No complete transients in this set yet.")
        extent = self._extent(len(transients[0][1]))
        low, high = _number(self._from.get()), _number(self._to.get())
        low = extent[0] if low is None else max(low, extent[0])
        high = extent[1] if high is None else min(high, extent[1])
        if high <= low:
            return self._message("Nothing in the chosen range.")
        column = self._channel_numbers.index(int(self._channel.get()[2:]))
        numbers = [n for n, _ in transients]
        available = len(self._trace(transients[0][1], column, (low, high))[0])
        if self._auto:
            self._set_fields(numbers[0], numbers[-1], available)
        self._of_transients.config(text=f"of {numbers[0]}–{numbers[-1]}")
        self._of_points.config(text=f"of {available}")
        first = int(_number(self._first.get()) or numbers[0])
        last = int(_number(self._last.get()) or numbers[-1])
        first, last = min(first, last), max(first, last)
        chosen = [(n, d) for n, d in transients if first <= n <= last]
        if not chosen:
            return self._message(f"No transients between {first} and {last}.")
        wanted = min(max(int(_number(self._points.get()) or available), 4), max(available, 4))
        points = min(wanted, max(MAX_POINTS // len(chosen), 4))
        style = self._style.get() if len(chosen) > 1 else "Lines"
        reduce = peaks if style == "Surface" else envelope
        lines = [reduce(*self._trace(data, column, (low, high)), points) for _, data in chosen]
        if not all(len(x) for x, _ in lines):
            return self._message("Nothing in the chosen range.")
        if style == "Surface":
            shortest = min(len(x) for x, _ in lines)
            lines = [(x[:shortest], values[:shortest]) for x, values in lines]
        bottom = min(float(values.min()) for _, values in lines)
        top = max(float(values.max()) for _, values in lines)
        signal = self._mode.get() == "Signal"
        if not signal:
            bottom = 0.0
        if top <= bottom:
            top = bottom + 1.0
        self._y_extent = (bottom, top)
        if self._y_range is not None:
            kept = max(bottom, self._y_range[0]), min(top, self._y_range[1])
            if kept[1] > kept[0]:
                bottom, top = kept
                lines = [(x, np.clip(values, bottom, top)) for x, values in lines]
        self._y_shown = (bottom, top)
        was_single, self._single = self._single, len(chosen) == 1
        if was_single != self._single:
            self._scene.start_view(front=self._single)
        self._x_range = (low, high)
        x_label, z_label = ("Time (s)", "Signal") if signal else ("Frequency (Hz)", "Amplitude")
        numbers = [n for n, _ in chosen]
        colours, heights = self._colouring(numbers, style, plot_style.PANEL)
        self._scene.draw(Traces(numbers, lines, (low, high), (bottom, top), x_label, z_label),
                         colours, heights, style)
        steps = np.linspace(0.0, 1.0, COLOUR_BAR_PX[1])
        if heights is not None:
            self._show_colour_bar(z_label, f"{bottom:.3g}", f"{top:.3g}", heights(steps))
        else:
            self._show_colour_bar("Transient", str(numbers[0]), str(numbers[-1]),
                                  trace_colours.along_numbers(numbers, colours, len(steps)))
        self._shown = (numbers, lines, x_label, z_label, style)
        reduced = f" (fewer than the {wanted} asked for)" if points < wanted else ""
        self._info.config(text=f"{self._channel.get()} · {len(chosen)} transient(s) x "
                               f"{max(len(x) for x, _ in lines)} points{reduced} · drag to turn, wheel to zoom, "
                               "drag the x or y numbers to cut",
                          foreground=theme.MUTED)

    def _colouring(self, numbers: list[int], style: str, background
                   ) -> tuple[np.ndarray, trace_colours.Scale | None]:
        """(a colour per transient, the colours by height of a surface or None)."""
        choice = self._colours.get()
        colours = trace_colours.trace_colours(numbers, choice, self._stops, self._chosen, background)
        return colours, trace_colours.scale(choice, self._stops) if style == "Surface" else None

    def _message(self, text: str) -> None:
        self._shown = None
        self._scene.clear()
        self._info.config(text=text, foreground=theme.MUTED)

    def _press(self, event) -> None:
        if event.button != 1:
            return
        for axis in CURSORS:
            hit = self._scene.numbers_at(axis, event.pos)
            if hit is None:
                continue
            anchor, direction = hit
            limits = self._x_range if axis == "x" else self._y_shown
            self._drag = (axis, float(np.asarray(event.pos[:2]) @ direction), direction, limits, anchor)
            self._scene.view.camera.interactive = False
            event.handled = True
            return

    def _motion(self, event) -> None:
        """Over the numbers of the x or y axis: a double arrow; dragged towards higher values
        the range narrows, the other way it widens, around the value where the drag started."""
        if self._drag is None:
            if event.button is None:
                over = (c for a, c in CURSORS.items() if self._scene.numbers_at(a, event.pos) is not None)
                self._scene.widget.config(cursor=next(over, ""))
            return
        axis, start, direction, (low, high), anchor = self._drag
        moved = float(np.asarray(event.pos[:2]) @ direction) - start
        factor = math.exp(-max(-2000.0, min(moved, 2000.0)) / DRAG_PIXELS_PER_E)
        extent = self._extent(len(self._transients()[0][1])) if axis == "x" else self._y_extent
        new_low = max(anchor - (anchor - low) * factor, extent[0])
        new_high = min(anchor + (high - anchor) * factor, extent[1])
        event.handled = True
        if new_high - new_low <= (4 / self._rate if axis == "x" else (extent[1] - extent[0]) * 1e-4):
            return
        whole = new_low <= extent[0] and new_high >= extent[1]
        if axis == "x":
            self._from.set("" if whole else f"{new_low:.6g}")
            self._to.set("" if whole else f"{new_high:.6g}")
        else:
            self._y_range = None if whole else (new_low, new_high)
        self.draw()

    def _release(self, event) -> None:
        if self._drag is None:
            return
        self._drag = None
        self._scene.view.camera.interactive = True
        event.handled = True

    def _open_vtk(self) -> None:
        if self._shown is None:
            return
        numbers, lines, x_label, z_label, style = self._shown
        title = f"{self._channel.get()} - {len(numbers)} transient(s)"
        try:
            colours, heights = self._colouring(numbers, style, vtk_viewer.BACKGROUND)
            path = vtk_viewer.save_traces(numbers, lines, x_label, z_label, title, colours, heights, style)
            vtk_viewer.launch(path)
        except OSError as e:
            self._info.config(text=f"Cannot open the VTK window: {english_error(e)}", foreground=theme.DANGER)

    def _save_image(self) -> None:
        if self._scene is None:
            return
        path = filedialog.asksaveasfilename(parent=self, title="Save the 3D plot", defaultextension=".png",
                                            filetypes=[("PNG image", "*.png")])
        if not path:
            return
        try:
            Image.fromarray(self._scene.render()).save(path)
        except (OSError, ValueError, RuntimeError) as e:
            self._info.config(text=f"Cannot save the image: {english_error(e)}", foreground=theme.DANGER)
