"""The values of a sweep: a typed list, or a linear or logarithmic sweep (start, end, points)."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk
from typing import Any, Callable

from zulf_nmr.experiment import sweep
from zulf_nmr.gui import theme
from zulf_nmr.gui.tooltip import Tooltip

SUMMARY_ITEMS = 6
LIST_LINES = 3


class ValuesEditor(ttk.Frame):
    """Values of a sweep. kind NUMBER offers a list or a linear or logarithmic sweep; TEXT and
    PATH a list with one value per line (PATH adds "Add files..."). values() gives them
    as text, numbers() as numbers; both raise ValueError with the reason when the input is wrong.
    on_change is called after every edit."""

    def __init__(self, parent: tk.Misc, on_change: Callable[[], None], style: str = "Card.TFrame",
                 initial_dir: Callable[[], str] | None = None, list_lines: int = LIST_LINES) -> None:
        super().__init__(parent, style=style)
        self._list_lines = list_lines
        self._on_change = on_change
        self._initial_dir = initial_dir
        self._kind = sweep.NUMBER
        self._mode = tk.StringVar(value=sweep.LIST)
        self._start, self._stop, self._count = tk.StringVar(value="1"), tk.StringVar(value="10"), tk.StringVar(value="10")
        self._traces = [(var, var.trace_add("write", lambda *_: self._changed()))
                        for var in (self._mode, self._start, self._stop, self._count)]
        self._build()

    def _build(self) -> None:
        self._mode_caption = theme.caption(self, "Values")
        self._mode_caption.grid(row=0, column=0, sticky="nw")
        self._mode_box = ttk.Combobox(self, textvariable=self._mode, values=list(sweep.MODES), state="readonly",
                                      width=12, font=theme.mono(9))
        self._mode_box.grid(row=0, column=1, sticky="nw", padx=(6, 10))
        self._list_frame = ttk.Frame(self, style="Card.TFrame")
        self._list = tk.Text(self._list_frame, height=self._list_lines, width=48, wrap="word", font=theme.mono(9),
                             background=theme.FIELD, foreground=theme.TEXT, insertbackground=theme.TEXT,
                             borderwidth=0, highlightthickness=1, highlightbackground=theme.BORDER,
                             highlightcolor=theme.ACCENT, padx=6, pady=4)
        self._list.pack(side="left", fill="both", expand=True)
        for event in ("<KeyRelease>", "<<Paste>>", "<<Cut>>", "<<Clear>>"):
            self._list.bind(event, lambda _e: self.after_idle(self._changed))
        self._files = ttk.Button(self._list_frame, text="Add files…", style="Small.TButton", command=self._add_files)
        self._files.pack(side="left", anchor="n", padx=(6, 0))
        self._range_frame = ttk.Frame(self, style="Card.TFrame")
        for column, (text, var, width) in enumerate((("Start", self._start, 10), ("End", self._stop, 10),
                                                     ("Points", self._count, 6))):
            theme.caption(self._range_frame, text).grid(row=0, column=2 * column, padx=(0 if column == 0 else 10, 4))
            ttk.Entry(self._range_frame, textvariable=var, width=width, font=theme.mono(9)).grid(row=0,
                                                                                                column=2 * column + 1)
        self._summary = ttk.Label(self, text="", style="Card.TLabel", foreground=theme.MUTED, font=theme.mono(8),
                                  wraplength=700, justify="left")
        self._summary.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self.columnconfigure(2, weight=1)
        Tooltip(self._list, "Separate the values with a new line, a semicolon or a space; a comma between digits "
                            "is a decimal comma (0,5). Paths: one per line.")
        self._layout()

    def set_kind(self, kind: str) -> None:
        """NUMBER, TEXT or PATH: what the values are."""
        if kind == self._kind:
            return
        self._kind = kind
        if kind != sweep.NUMBER:
            self._mode.set(sweep.LIST)
        self._layout()
        self._changed()

    def _layout(self) -> None:
        numeric = self._kind == sweep.NUMBER
        if numeric:
            self._mode_box.grid()
            self._mode_caption.grid()
        else:
            self._mode_box.grid_remove()
            self._mode_caption.grid_remove()
        self._list_frame.grid_forget()
        self._range_frame.grid_forget()
        if self._mode.get() == sweep.LIST:
            self._list_frame.grid(row=0, column=2, sticky="ew")
            self._files.pack_forget()
            if self._kind == sweep.PATH:
                self._files.pack(side="left", anchor="n", padx=(6, 0))
        else:
            self._range_frame.grid(row=0, column=2, sticky="w")

    def _changed(self) -> None:
        self._layout()
        self._show_summary()
        self._on_change()

    def _add_files(self) -> None:
        paths = filedialog.askopenfilenames(parent=self, title="Choose the files of the sweep",
                                            initialdir=self._initial_dir() if self._initial_dir else None,
                                            filetypes=[("AWG sequence", "*.npz"), ("All files", "*.*")])
        if paths:
            text = self._list.get("1.0", "end").rstrip()
            self._list.insert("end", ("\n" if text else "") + "\n".join(sorted(paths)))
            self._changed()

    def values(self) -> list[str]:
        """The values as text, in the order of the sweep."""
        if self._kind != sweep.NUMBER:
            items = [line.strip() for line in self._list.get("1.0", "end").splitlines() if line.strip()]
        else:
            items = [sweep.format_number(v) for v in self.numbers()]
        if not items:
            raise ValueError("no values")
        if len(items) > sweep.MAX_VALUES:
            raise ValueError(f"{len(items)} values - at most {sweep.MAX_VALUES}")
        return items

    def numbers(self) -> list[float]:
        mode = self._mode.get()
        if mode == sweep.LIST:
            values = sweep.parse_numbers(self._list.get("1.0", "end"))
        else:
            try:
                start = float(self._start.get().replace(",", "."))
                stop = float(self._stop.get().replace(",", "."))
            except ValueError:
                raise ValueError("start and end must be numbers") from None
            try:
                count = int(self._count.get())
            except ValueError:
                raise ValueError("the number of points must be a whole number") from None
            values = (sweep.linear if mode == sweep.LINEAR else sweep.logarithmic)(start, stop, count)
        if not values:
            raise ValueError("no values")
        if len(values) > sweep.MAX_VALUES:
            raise ValueError(f"{len(values)} values - at most {sweep.MAX_VALUES}")
        return values

    def _show_summary(self) -> None:
        try:
            items = self.values()
        except ValueError as e:
            self._summary.config(text=str(e), foreground=theme.DANGER)
            return
        shown = ", ".join(items[:SUMMARY_ITEMS]) + (f", … {items[-1]}" if len(items) > SUMMARY_ITEMS else "")
        if self._kind == sweep.PATH:
            shown = ", ".join(item.replace("\\", "/").rsplit("/", 1)[-1] for item in items[:SUMMARY_ITEMS])
        self._summary.config(text=f"{len(items)} value(s): {shown}", foreground=theme.MUTED)

    def settings(self) -> dict[str, Any]:
        return {"mode": self._mode.get(), "list": self._list.get("1.0", "end").strip(), "start": self._start.get(),
                "stop": self._stop.get(), "count": self._count.get()}

    def restore(self, saved: object) -> None:
        """Fields of an earlier settings(); anything else is ignored."""
        if not isinstance(saved, dict):
            return
        if saved.get("mode") in sweep.MODES and self._kind == sweep.NUMBER:
            self._mode.set(saved["mode"])
        for key, var in (("start", self._start), ("stop", self._stop), ("count", self._count)):
            if isinstance(saved.get(key), str):
                var.set(saved[key])
        if isinstance(saved.get("list"), str):
            self.set_text(saved["list"])

    def set_text(self, text: str) -> None:
        """A typed list in place of the values."""
        if self._kind == sweep.NUMBER:
            self._mode.set(sweep.LIST)
        self._list.delete("1.0", "end")
        self._list.insert("1.0", text)
        self._changed()

    def restyle(self) -> None:
        self._list.config(background=theme.FIELD, foreground=theme.TEXT, insertbackground=theme.TEXT,
                          highlightbackground=theme.BORDER, highlightcolor=theme.ACCENT)

    def destroy(self) -> None:
        for var, name in self._traces:
            try:
                var.trace_remove("write", name)
            except tk.TclError:
                pass
        self._traces = []
        super().destroy()
