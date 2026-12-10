"""The Sequence editor console: the timeline editor and, in a second tab, the sweep of a parameter."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Callable

from zulf_nmr.experiment.parser import SystemConfig
from zulf_nmr.gui.sequence_editor import SequenceEditorPanel
from zulf_nmr.gui.sweep_panel import SweepPanel


class SequenceSection(ttk.Frame):
    """Tabs "Sequence" (SequenceEditorPanel) and "Sweep parameter" (SweepPanel). The sweep tab
    is built when it is opened first."""

    def __init__(self, parent: tk.Misc, system: Callable[[], SystemConfig], data_dir: Path,
                 on_saved: Callable[[Path], None] | None = None,
                 on_add_to_queue: Callable[[Path], None] | None = None,
                 on_add_many_to_queue: Callable[[list[Path]], None] | None = None) -> None:
        super().__init__(parent)
        self._system = system
        self._data_dir = data_dir
        self._on_add_many = on_add_many_to_queue
        self._tabs = ttk.Notebook(self)
        self._tabs.pack(fill="both", expand=True)
        self.editor = SequenceEditorPanel(self._tabs, system, data_dir, on_saved=on_saved,
                                          on_add_to_queue=on_add_to_queue)
        self._tabs.add(self.editor, text="Sequence")
        self._sweep: SweepPanel | None = None
        self._placeholder = ttk.Frame(self._tabs)
        self._tabs.add(self._placeholder, text="Sweep parameter")
        self._tabs.bind("<<NotebookTabChanged>>", self._tab_changed)

    def _tab_changed(self, _event=None) -> None:
        if self._sweep is None and self._tabs.select() == str(self._placeholder):
            self._sweep = SweepPanel(self._tabs, lambda: self._system().hardware_limits, self._data_dir,
                                     current_file=lambda: self.editor.current_path,
                                     on_add_to_queue=self._on_add_many)
            self._tabs.forget(self._placeholder)
            self._placeholder.destroy()
            self._tabs.add(self._sweep, text="Sweep parameter")
            self._tabs.select(self._sweep)

    def restyle(self) -> None:
        self.editor.restyle()
        if self._sweep is not None:
            self._sweep.restyle()
