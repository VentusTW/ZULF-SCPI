"""Sweep parameter: a series of experiment files made from one, with one value changed."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from zulf_nmr.core.errors import english_error
from zulf_nmr.experiment import sweep
from zulf_nmr.experiment.parser import ConfigError, HardwareLimits, parse_experiment
from zulf_nmr.gui import theme, user_settings
from zulf_nmr.gui.busy import busy
from zulf_nmr.gui.sweep_values import ValuesEditor
from zulf_nmr.gui.tooltip import Tooltip

_SETTINGS = "sweep_parameter"


class _Entry:
    """One file of the series: its name, the value, the data and what is wrong with it."""

    def __init__(self, name: str, value: str, data: dict[str, Any], errors: list[str]) -> None:
        self.name, self.value, self.data, self.errors = name, value, data, errors


class SweepPanel(ttk.Frame):
    """Choose an experiment file and one of its parameters, type the values (a list, or a linear
    or logarithmic sweep) and make one file for every value in a folder. Each file is a copy of
    the source in which only the value of that parameter is different. The checks are those of
    an experiment file; files with problems are shown in red and are not written."""

    def __init__(self, parent: tk.Misc, limits: Callable[[], HardwareLimits], initial_dir: Path,
                 current_file: Callable[[], Path | None] | None = None,
                 on_add_to_queue: Callable[[list[Path]], None] | None = None) -> None:
        super().__init__(parent, padding=(18, 16, 18, 16))
        self._limits = limits
        self._initial_dir = initial_dir
        self._current_file = current_file
        self._on_add_to_queue = on_add_to_queue
        self._data: dict[str, Any] | None = None
        self._parameters: list[sweep.Parameter] = []
        self._entries: list[_Entry] = []
        self._written: list[Path] = []
        self._pending: str | None = None

        saved = user_settings.load_section(_SETTINGS)
        self._source = tk.StringVar(value=user_settings.text(saved, "source", ""))
        self._target = tk.StringVar(value=user_settings.text(saved, "target", ""))
        self._parameter = tk.StringVar()
        self._name_value = tk.BooleanVar(value=saved.get("name_value") is True)
        self._build_ui()
        self._values.restore(saved.get("values"))
        for var in (self._source,):
            var.trace_add("write", lambda *_: self._source_changed())
        for var in (self._target, self._parameter, self._name_value):
            var.trace_add("write", lambda *_: self._schedule())
        self._source_changed()

    def _build_ui(self) -> None:
        head = theme.card(self, padding=12)
        head.pack(side="top", fill="x")
        theme.heading(head.body, "Sweep parameter").pack(side="left")
        self._badge = theme.Badge(head.body, "", theme.MUTED)
        self._badge.pack(side="left", padx=10)

        source = theme.card(self, padding=12)
        source.pack(side="top", fill="x", pady=(12, 0))
        theme.caption(source.body, "1. Source experiment file").grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Entry(source.body, textvariable=self._source, font=theme.mono(10)).grid(
            row=1, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(source.body, text="Browse…", style="Small.TButton", command=self._browse_source).grid(
            row=1, column=1, padx=(6, 0), pady=(4, 0))
        use = ttk.Button(source.body, text="Use the file of the sequence editor", style="Small.TButton",
                         command=self._use_current)
        use.grid(row=1, column=2, padx=(6, 0), pady=(4, 0))
        Tooltip(use, "The experiment file that is open (and saved) in the Sequence editor tab")
        self._source_note = ttk.Label(source.body, text="", style="Card.TLabel", foreground=theme.MUTED,
                                      font=theme.mono(8))
        self._source_note.grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))
        source.body.columnconfigure(0, weight=1)

        choice = theme.card(self, padding=12)
        choice.pack(side="top", fill="x", pady=(12, 0))
        theme.caption(choice.body, "2. Parameter to sweep and its values").pack(side="top", anchor="w")
        row = ttk.Frame(choice.body, style="Card.TFrame")
        row.pack(side="top", fill="x", pady=(4, 8))
        theme.caption(row, "Parameter").pack(side="left")
        self._box = ttk.Combobox(row, textvariable=self._parameter, state="readonly", font=theme.mono(9), width=70)
        self._box.pack(side="left", padx=(6, 12), fill="x", expand=True)
        Tooltip(self._box, "A number of the file, the AWG sequence file, the time of an event or an argument of "
                           "its command (e.g. the current of a :SHIM:CURRent)")
        self._current = ttk.Label(row, text="", style="Card.TLabel", foreground=theme.MUTED, font=theme.mono(9))
        self._current.pack(side="left")
        self._values = ValuesEditor(choice.body, self._schedule,
                                    initial_dir=lambda: str(self._initial_dir / "sequences"))
        self._values.pack(side="top", fill="x")

        output = theme.card(self, padding=12)
        output.pack(side="top", fill="both", expand=True, pady=(12, 0))
        theme.caption(output.body, "3. Folder for the new files").pack(side="top", anchor="w")
        folder = ttk.Frame(output.body, style="Card.TFrame")
        folder.pack(side="top", fill="x", pady=(4, 8))
        ttk.Entry(folder, textvariable=self._target, font=theme.mono(10)).pack(side="left", fill="x", expand=True)
        ttk.Button(folder, text="Browse…", style="Small.TButton", command=self._browse_target).pack(
            side="left", padx=(6, 12))
        add_value = ttk.Checkbutton(folder, text="Add the value to experiment_name", variable=self._name_value,
                                    style="Card.TCheckbutton")
        add_value.pack(side="left")
        Tooltip(add_value, "Otherwise the new files differ from the source only in the swept value")
        self._queue_button = ttk.Button(folder, text="Add to queue", command=self._add_to_queue, state="disabled")
        self._queue_button.pack(side="right")
        self._generate_button = ttk.Button(folder, text="Generate files", style="Accent.TButton", command=self._generate)
        self._generate_button.pack(side="right", padx=(0, 6))

        table = ttk.Frame(output.body, style="Card.TFrame")
        table.pack(side="top", fill="both", expand=True)
        self._tree = ttk.Treeview(table, columns=("file", "value", "check"), show="headings", selectmode="browse",
                                  height=8)
        for column, text, width in (("file", "File", 360), ("value", "Value", 220), ("check", "Check", 360)):
            self._tree.heading(column, text=text)
            self._tree.column(column, width=width, anchor="w")
        self._tree.tag_configure("bad", foreground=theme.DANGER)
        scroll = ttk.Scrollbar(table, orient="vertical", command=self._tree.yview)
        self._tree.config(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self._tree.pack(side="left", fill="both", expand=True)
        self._result = ttk.Label(output.body, text="", style="Card.TLabel", foreground=theme.MUTED,
                                 font=theme.mono(9))
        self._result.pack(side="top", anchor="w", pady=(8, 0))

    def restyle(self) -> None:
        self._tree.tag_configure("bad", foreground=theme.DANGER)
        self._values.restyle()

    def destroy(self) -> None:
        self._save_settings()
        super().destroy()

    def _save_settings(self) -> None:
        user_settings.save_section(_SETTINGS, {
            "source": self._source.get(), "target": self._target.get(), "name_value": self._name_value.get(),
            "values": self._values.settings()})

    def _browse_source(self) -> None:
        current = Path(self._source.get()).parent if self._source.get().strip() else self._initial_dir
        path = filedialog.askopenfilename(parent=self, title="Source experiment file",
                                          initialdir=current if current.is_dir() else self._initial_dir,
                                          filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if path:
            self._source.set(path)

    def _use_current(self) -> None:
        path = self._current_file() if self._current_file else None
        if path is None:
            messagebox.showinfo("Sweep parameter", "The Sequence editor has no saved experiment file open.",
                                parent=self)
            return
        self._source.set(str(path))

    def _browse_target(self) -> None:
        current = self._target.get().strip()
        path = filedialog.askdirectory(parent=self, title="Folder for the new experiment files",
                                       initialdir=current if current and Path(current).is_dir()
                                       else self._source_dir(), mustexist=False)
        if path:
            self._target.set(path)

    def _source_dir(self) -> Path:
        text = self._source.get().strip()
        return Path(text).parent if text else self._initial_dir

    def _source_changed(self) -> None:
        """Read the source file and list its parameters."""
        text = self._source.get().strip()
        previous = self._parameter.get()
        self._data, self._parameters = None, []
        if text:
            try:
                self._data = sweep.load_json(text)
                self._parameters = sweep.list_parameters(self._data)
                self._source_note.config(text=f"{len(self._parameters)} parameters", foreground=theme.MUTED)
            except ValueError as e:
                self._source_note.config(text=f"cannot be read: {english_error(e)}", foreground=theme.DANGER)
        else:
            self._source_note.config(text="", foreground=theme.MUTED)
        labels = [p.label for p in self._parameters]
        self._box.config(values=labels)
        self._parameter.set(previous if previous in labels else (labels[0] if labels else ""))
        if not self._target.get().strip() and text:
            self._target.set(str(Path(text).parent / f"{Path(text).stem}_sweep"))
        self._schedule()

    def _selected(self) -> sweep.Parameter | None:
        label = self._parameter.get()
        return next((p for p in self._parameters if p.label == label), None)

    def _schedule(self) -> None:
        if self._pending is None:
            self._pending = self.after_idle(self._refresh)

    def _refresh(self) -> None:
        """Make the files of the series (in memory), check them and show the list."""
        self._pending = None
        parameter = self._selected()
        self._entries = []
        self._tree.delete(*self._tree.get_children())
        self._written = []
        self._queue_button.config(state="disabled")
        if parameter is None or self._data is None:
            self._current.config(text="")
            self._badge.set("choose a source file", theme.MUTED)
            self._generate_button.config(state="disabled")
            return
        self._current.config(text=f"now: {parameter.current}")
        self._values.set_kind(parameter.kind)
        try:
            values = self._values.values()
            if parameter.kind == sweep.NUMBER:
                values = [sweep.format_number(float(v)) for v in values]
        except ValueError as e:
            self._badge.set(str(e), theme.DANGER)
            self._generate_button.config(state="disabled")
            return
        target = Path(self._target.get().strip()) if self._target.get().strip() else None
        source_dir = self._source_dir()
        stem = Path(self._source.get()).stem
        labels = [Path(v).stem if parameter.kind == sweep.PATH else v for v in values]
        names = sweep.series_names(stem, labels, ".json")
        base = target or source_dir
        for name, value, label in zip(names, values, labels):
            try:
                data = sweep.make_file(self._data, parameter, value, source_dir, base,
                                       label if self._name_value.get() else "")
                errors = self._check(data, base)
            except (ValueError, KeyError, IndexError) as e:
                data, errors = {}, [english_error(e)]
            self._entries.append(_Entry(name, value, data, errors))
            self._tree.insert("", "end", values=(name, value, errors[0] if errors else "ok"),
                              tags=("bad",) if errors else ())
        bad = sum(1 for e in self._entries if e.errors)
        self._badge.set(f"{len(self._entries)} file(s)" + (f", {bad} with problems" if bad else ""),
                        theme.DANGER if bad else theme.ACCENT)
        self._generate_button.config(state="normal" if target is not None and len(self._entries) > bad else "disabled")

    def _check(self, data: dict[str, Any], base_dir: Path) -> list[str]:
        try:
            parse_experiment(data, self._limits(), base_dir=base_dir)
        except ConfigError as e:
            return list(e.errors)
        return []

    def _generate_files(self) -> tuple[list[Path], list[str]]:
        target = Path(self._target.get().strip())
        target.mkdir(parents=True, exist_ok=True)
        written, failed = [], []
        for entry in self._entries:
            if entry.errors:
                continue
            try:
                sweep.write_json(target / entry.name, entry.data)
                written.append(target / entry.name)
            except OSError as e:
                failed.append(f"{entry.name}: {english_error(e)}")
        return written, failed

    def _generate(self) -> None:
        if self._pending is not None:
            self.after_cancel(self._pending)
            self._refresh()
        target = Path(self._target.get().strip())
        count = sum(1 for e in self._entries if not e.errors)
        if count > sweep.CONFIRM_ABOVE and not messagebox.askyesno(
                "Sweep parameter", f"Generate {count} experiment files?", parent=self):
            return
        existing = [e.name for e in self._entries if not e.errors and (target / e.name).exists()]
        if existing and not messagebox.askyesno(
                "Sweep parameter", f"{len(existing)} file(s) already exist in the folder, e.g. {existing[0]}.\n\n"
                                   "Replace them?", parent=self):
            return
        try:
            with busy(self, "Writing the experiment files…"):
                written, failed = self._generate_files()
        except OSError as e:
            messagebox.showerror("Sweep parameter", f"Cannot use the folder: {english_error(e)}", parent=self)
            return
        self._written = written
        skipped = sum(1 for e in self._entries if e.errors)
        text = f"{len(written)} file(s) written to {target}"
        if skipped:
            text += f"; {skipped} left out because of problems (red)"
        if failed:
            text += "; not written: " + "; ".join(failed)
        self._result.config(text=text, foreground=theme.DANGER if failed else theme.OK)
        self._queue_button.config(state="normal" if written and self._on_add_to_queue else "disabled")
        self._save_settings()

    def _add_to_queue(self) -> None:
        if self._written and self._on_add_to_queue:
            self._on_add_to_queue(list(self._written))
