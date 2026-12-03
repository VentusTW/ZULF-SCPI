"""A round button drawn antialiased, with an arrow, a plus or minus sign or a text symbol."""

from __future__ import annotations

import tkinter as tk
from typing import Callable

from PIL import Image, ImageDraw, ImageTk

from zulf_nmr.gui import theme

ROUND_BUTTON_PX = 30
ROUND_BUTTON_OVERSAMPLE = 4


class RoundButton(tk.Canvas):
    """A round button drawn smooth (antialiased) in the theme's colours, with an arrow
    (text "up", "down", "left" or "right"), a plus or minus sign ("plus", "minus") or a text
    symbol; state() and instate() as on
    a ttk button, for "disabled"."""

    def __init__(self, parent: tk.Misc, text: str, command: Callable[[], None]) -> None:
        size = ROUND_BUTTON_PX
        super().__init__(parent, width=size, height=size, highlightthickness=0, borderwidth=0, cursor="hand2")
        self._command = command
        self._arrow = text if text in ARROWS or text in SIGNS else None
        self._disabled = self._hover = self._pressed = False
        self._images: dict[str, ImageTk.PhotoImage] = {}
        self._circle = self.create_image(size // 2, size // 2)
        self._symbol = self.create_text(size // 2, size // 2, text="" if self._arrow else text, font=theme.sans(11))
        self.bind("<Enter>", lambda _e: self._set(hover=True))
        self.bind("<Leave>", lambda _e: self._set(hover=False, pressed=False))
        self.bind("<ButtonPress-1>", lambda _e: self._set(pressed=True))
        self.bind("<ButtonRelease-1>", self._release)
        self.recolor({})

    def recolor(self, _mapping: dict[str, str]) -> None:
        """Draw the circles again in the current theme's colours."""
        looks = (("normal", theme.RAISED, theme.BORDER, theme.TEXT),
                 ("hover", theme.RAISED_HOVER, theme.ACCENT, theme.ACCENT),
                 ("pressed", theme.SELECTION, theme.ACCENT, theme.ACCENT),
                 ("disabled", theme.SURFACE, theme.BORDER, theme.DIM))
        self._images = {state: _circle_image(fill, border, self._arrow, symbol)
                        for state, fill, border, symbol in looks}
        self.config(background=theme.PANEL)
        self._paint()

    def state(self, states: list[str]) -> None:
        if "disabled" in states:
            self._set(disabled=True)
        elif "!disabled" in states:
            self._set(disabled=False)

    def instate(self, states: list[str]) -> bool:
        return all(self._disabled if s == "disabled" else not self._disabled for s in states
                   if s in ("disabled", "!disabled"))

    def invoke(self) -> None:
        if not self._disabled:
            self._command()

    def _release(self, event) -> None:
        inside = 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()
        was_pressed = self._pressed
        self._set(pressed=False)
        if was_pressed and inside:
            self.invoke()

    def _set(self, **flags: bool) -> None:
        for name, value in flags.items():
            setattr(self, f"_{name}", value)
        self._paint()

    def _paint(self) -> None:
        state = ("disabled" if self._disabled else "pressed" if self._pressed and self._hover
                 else "hover" if self._hover else "normal")
        self.itemconfigure(self._circle, image=self._images[state])
        self.itemconfigure(self._symbol, fill=theme.DIM if self._disabled else
                           theme.ACCENT if state != "normal" else theme.TEXT)
        self.config(cursor="arrow" if self._disabled else "hand2")


ARROWS = {"up": ((-1.0, 0.5), (0.0, -0.5), (1.0, 0.5)), "down": ((-1.0, -0.5), (0.0, 0.5), (1.0, -0.5)),
          "left": ((0.5, -1.0), (-0.5, 0.0), (0.5, 1.0)), "right": ((-0.5, -1.0), (0.5, 0.0), (-0.5, 1.0))}
SIGNS = {"plus": (((-1.0, 0.0), (1.0, 0.0)), ((0.0, -1.0), (0.0, 1.0))), "minus": (((-1.0, 0.0), (1.0, 0.0)),)}
ARROW_RADIUS = 0.2
ARROW_STROKE_PX = 2.2


def _circle_image(fill: str, border: str, arrow: str | None, symbol: str) -> ImageTk.PhotoImage:
    """A filled circle with a 1 px border and the arrow (a chevron pointing that way, with
    rounded ends), drawn large and scaled down so the edges are smooth."""
    big = ROUND_BUTTON_PX * ROUND_BUTTON_OVERSAMPLE
    image = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((0, 0, big - 1, big - 1), fill=fill, outline=border, width=ROUND_BUTTON_OVERSAMPLE)
    if arrow:
        centre, radius = big / 2, big * ARROW_RADIUS
        stroke = round(ARROW_STROKE_PX * ROUND_BUTTON_OVERSAMPLE)
        for shape in SIGNS.get(arrow, (ARROWS.get(arrow),)):
            points = [(centre + radius * dx, centre + radius * dy) for dx, dy in shape]
            draw.line(points, fill=symbol, width=stroke, joint="curve")
            for x, y in (points[0], points[-1]):
                draw.ellipse((x - stroke / 2, y - stroke / 2, x + stroke / 2, y + stroke / 2), fill=symbol)
    return ImageTk.PhotoImage(image.resize((ROUND_BUTTON_PX, ROUND_BUTTON_PX), Image.LANCZOS))
