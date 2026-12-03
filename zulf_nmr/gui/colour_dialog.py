"""Window for choosing the colours of the 3D view: the stops of the gradient or one colour
per transient. Every change is shown at once."""

from __future__ import annotations

import tkinter as tk
from tkinter import colorchooser, ttk
from typing import Callable

from matplotlib.colors import to_rgb

from zulf_nmr.gui import theme, trace_colours

COLUMNS = 6
LIST_PX = (520, 320)


def _text_colour(background: str) -> str:
    r, g, b = to_rgb(background)
    return "#000000" if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else "#ffffff"


class ColourDialog(tk.Toplevel):
    """Changes `stops` (gradient) or `chosen` (transient number -> colour) in place and
    calls on_change after each change."""

    def __init__(self, master: tk.Misc, choice: str, numbers: list[int], stops: list[str],
                 chosen: dict[str, str], on_change: Callable[[], None]) -> None:
        super().__init__(master, background=theme.BACKGROUND)
        self._numbers, self._stops, self._chosen, self._on_change = numbers, stops, chosen, on_change
        self._per_transient = choice == trace_colours.PER_TRANSIENT
        self._buttons: list[tuple[tk.Button, str | int]] = []
        self.title("Colour of each transient" if self._per_transient else "Gradient")
        self.resizable(False, False)
        self.transient(master.winfo_toplevel())
        frame = ttk.Frame(self, padding=12)
        frame.pack(fill="both", expand=True)
        if self._per_transient:
            self._build_transients(frame)
        else:
            self._build_stops(frame)
        bottom = ttk.Frame(frame)
        bottom.pack(side="bottom", fill="x", pady=(12, 0))
        ttk.Button(bottom, text="Close", style="Accent.TButton", command=self.destroy).pack(side="right")
        ttk.Button(bottom, text="Reset", command=self._reset).pack(side="right", padx=(0, 8))
        self._paint()
        self.bind("<Escape>", lambda _e: self.destroy())
        x, y = self.winfo_pointerxy()
        self.geometry(f"+{max(x - 200, 0)}+{y + 16}")
        theme.title_bar(self)
        self.grab_set()

    def _swatch(self, parent: tk.Misc, key: str | int, text: str) -> tk.Button:
        button = tk.Button(parent, text=text, width=8, relief="flat", font=theme.mono(9),
                           command=lambda: self._pick(key))
        self._buttons.append((button, key))
        return button

    def _build_stops(self, frame: ttk.Frame) -> None:
        row = ttk.Frame(frame)
        row.pack(side="top")
        for index, text in enumerate(("Start", "Middle", "End")):
            self._swatch(row, index, text).pack(side="left", padx=3)

    def _build_transients(self, frame: ttk.Frame) -> None:
        ttk.Label(frame, text="Click a transient to choose its colour.").pack(side="top", anchor="w", pady=(0, 8))
        page = theme.ScrollPage(frame)
        page.view.config(width=LIST_PX[0], height=LIST_PX[1])
        page.pack(side="top", fill="both", expand=True)
        for position, number in enumerate(self._numbers):
            button = self._swatch(page.inner, str(number), str(number))
            button.grid(row=position // COLUMNS, column=position % COLUMNS, padx=3, pady=3)
            page.bind_wheel(button)

    def _colour(self, key: str | int) -> str:
        if self._per_transient:
            return self._chosen.get(key, trace_colours.default_colour(int(key)))
        return self._stops[key]

    def _paint(self) -> None:
        for button, key in self._buttons:
            colour = self._colour(key)
            button.config(background=colour, activebackground=colour, foreground=_text_colour(colour),
                          activeforeground=_text_colour(colour))

    def _pick(self, key: str | int) -> None:
        colour = colorchooser.askcolor(color=self._colour(key), parent=self, title="Choose a colour")[1]
        if colour is None:
            return
        if self._per_transient:
            self._chosen[key] = colour
        else:
            self._stops[key] = colour
        self._changed()

    def _reset(self) -> None:
        if self._per_transient:
            for number in self._numbers:
                self._chosen.pop(str(number), None)
        else:
            self._stops[:] = trace_colours.DEFAULT_STOPS
        self._changed()

    def _changed(self) -> None:
        self._paint()
        self._on_change()
