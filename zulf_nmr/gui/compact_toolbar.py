"""Matplotlib's Tk toolbar with smaller icons, for plots that have little room."""

from __future__ import annotations

import tkinter as tk

import numpy as np
from matplotlib import cbook
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
from PIL import Image, ImageTk

ICON_PX = 18
TOOLBAR_HEIGHT_PX = 32


class CompactToolbar(NavigationToolbar2Tk):
    """The standard toolbar, its icons ICON_PX pixels square instead of 24 and in a lower strip."""

    def __init__(self, canvas, window=None, *, pack_toolbar=True) -> None:
        super().__init__(canvas, window, pack_toolbar=pack_toolbar)
        self.config(height=TOOLBAR_HEIGHT_PX)

    def _set_image_for_button(self, button: tk.Widget) -> None:
        """The icon in the colour of the button's text (the icons are black), scaled to ICON_PX."""
        if button._image_file is None:
            return
        path = cbook._get_data_path("images", button._image_file)
        with Image.open(path) as source:
            icon = source.convert("RGBA")
        size = (ICON_PX, ICON_PX)
        foreground = (255 / 65535) * np.array(button.winfo_rgb(button.cget("foreground")))
        pixels = np.asarray(icon).copy()
        pixels[(pixels[..., :3] == 0).all(axis=-1), :3] = foreground
        plain = ImageTk.PhotoImage(icon.resize(size, Image.LANCZOS), master=self)
        coloured = ImageTk.PhotoImage(Image.fromarray(pixels).resize(size, Image.LANCZOS), master=self)
        button._ntimage, button._ntimage_alt = plain, coloured
        dark = max(button.winfo_rgb(button.cget("background"))) < 65535 / 2
        options = {"image": coloured if dark else plain}
        if isinstance(button, tk.Checkbutton) and button.cget("selectcolor") != "":
            options["selectimage"] = coloured
        button.configure(**options, height=ICON_PX, width=ICON_PX)
