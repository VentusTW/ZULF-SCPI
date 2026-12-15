"""System panel: the settings the program works with - where they come from, the
connection, the hardware limits, the event durations and the folders."""

from __future__ import annotations

import os
import subprocess
import sys
import tkinter as tk
from dataclasses import fields
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Callable

from zulf_nmr.core.errors import english_error
from zulf_nmr.core.mock_device import MockSettings
from zulf_nmr.experiment.parser import SystemConfig
from zulf_nmr.gui import theme, user_settings
from zulf_nmr.gui.tooltip import Tooltip
from zulf_nmr.version import version_text

_LIMIT_NAMES = {
    "max_shim_current_mA": ("Max shim current", "mA"),
    "max_awg_amplitude_A": ("Max AWG amplitude", "A"),
    "max_awg_sample_rate_hz": ("Max AWG sample rate", "Hz"),
    "motor_timeout_s": ("Motor timeout", "s"),
}


_MOCK_SETTINGS = "mock_device"
_SAVE_DELAY_MS = 600

_MOCK_FIELDS = (
    ("lost_reply_pct", "Lost replies", "%", "A reply to a data chunk never arrives: the program waits and asks again."),
    ("damaged_chunk_pct", "Damaged acquisition chunks", "%",
     "A chunk of ADC data arrives with a wrong checksum: the program asks for it again."),
    ("wrong_index_pct", "Acquisition chunks with a wrong index", "%",
     "A chunk arrives numbered as the next one: the program asks for it again."),
    ("awg_crc_error_pct", "AWG chunks rejected (err-4)", "%",
     "The device refuses an AWG chunk for its checksum: the program sends it again."),
)
_MOCK_PARAMETERS = (
    ("latency_ms", "Delay of every reply", "ms", "How long the device takes to answer."),
    ("chunk_samples", "Samples in a data chunk", "", "The size of the chunks the device gives the ADC data in."),
    ("max_transient_s", "Longest simulated transient", "s",
     "A sequence longer than this runs faster than real time in the simulation. 0 = real time."),
)


def open_folder(path: Path) -> None:
    """Show a folder in the system's file manager."""
    if sys.platform == "win32":
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class SystemPanel(ttk.Frame):
    """Read-only view of the system settings, refreshed by show()."""

    def __init__(self, parent: tk.Misc, results_dir: Callable[[], Path],
                 on_load_connection: Callable[[], None], mock: MockSettings) -> None:
        super().__init__(parent, padding=(18, 16, 18, 16))
        self._results_dir = results_dir
        self._mock = mock
        self._mock_vars: dict[str, tk.StringVar] = {}
        self._mock_entries: dict[str, ttk.Entry] = {}
        self._save_job: str | None = None
        page = theme.ScrollPage(self)
        page.pack(fill="both", expand=True)
        self._page = page

        head = theme.card(page.inner, padding=12)
        head.pack(side="top", fill="x")
        theme.heading(head.body, "System").pack(side="left")
        theme.Badge(head.body, f"ZULF-SCPI {version_text()}", theme.ACCENT).pack(side="left", padx=10)
        ttk.Button(head.body, text="Load connection…", command=on_load_connection).pack(side="right")

        columns = ttk.Frame(page.inner)
        columns.pack(side="top", fill="x", pady=(12, 0))
        columns.columnconfigure((0, 1), weight=1, uniform="col")
        self._source = self._section(columns, "Settings file", 0, 0)
        self._connection = self._section(columns, "Connection", 0, 1)
        self._limits = self._section(columns, "Hardware limits (checked in every experiment file)", 1, 0)
        self._durations = self._section(columns, "Event durations used on the timeline", 1, 1)
        self._folders = self._section(columns, "Folders", 2, 0)
        self._build_mock(self._section(columns, "Mock device (the instrument when SIMULATION is on)", 2, 1))

    def _section(self, parent: tk.Misc, title: str, row: int, column: int) -> ttk.Frame:
        card = theme.card(parent, padding=12)
        card.grid(row=row, column=column, sticky="nsew", padx=(0 if column == 0 else 6, 6 if column == 0 else 0),
                  pady=(0, 12))
        theme.caption(card.body, title).pack(side="top", anchor="w", pady=(0, 8))
        self._page.bind_wheel(card.body)
        body = ttk.Frame(card.body, style="Card.TFrame")
        body.pack(side="top", fill="x")
        return body

    def _build_mock(self, body: ttk.Frame) -> None:
        self._faults = tk.BooleanVar(value=self._mock.faults)
        faults = ttk.Checkbutton(body, text="Simulate faults of the transmission", variable=self._faults,
                                 style="Card.TCheckbutton", command=self._mock_changed)
        faults.pack(side="top", anchor="w")
        Tooltip(faults, "On: the percentages below are the chance of every fault for every chunk exchanged. "
                        "Off: the device never fails. Takes effect at once, also while a queue runs.")
        for name, label, unit, tip in _MOCK_FIELDS + _MOCK_PARAMETERS:
            self._mock_row(body, name, label, unit, tip)
        ttk.Label(body, text="The faults concern the data chunks only: AWG upload and ADC acquisition.",
                  style="Card.TLabel", foreground=theme.MUTED, font=theme.sans(9), wraplength=520,
                  justify="left").pack(side="top", anchor="w", pady=(6, 0))

    def _mock_row(self, body: ttk.Frame, name: str, label: str, unit: str, tip: str) -> None:
        row = ttk.Frame(body, style="Card.TFrame")
        row.pack(side="top", fill="x", pady=2)
        text = ttk.Label(row, text=label, style="Card.TLabel", foreground=theme.MUTED, font=theme.mono(9), width=38)
        text.pack(side="left")
        variable = tk.StringVar(value=f"{getattr(self._mock, name):g}")
        entry = ttk.Entry(row, textvariable=variable, width=8, font=theme.mono(9))
        entry.pack(side="left")
        ttk.Label(row, text=unit, style="Card.TLabel", foreground=theme.MUTED, font=theme.mono(9)).pack(
            side="left", padx=(6, 0))
        variable.trace_add("write", lambda *_: self._mock_changed())
        for widget in (text, entry):
            Tooltip(widget, tip)
        self._mock_vars[name], self._mock_entries[name] = variable, entry

    def _mock_changed(self) -> None:
        """Take the values typed so far that are valid (the others turn red) and save them."""
        self._mock.faults = self._faults.get()
        for name, variable in self._mock_vars.items():
            low, high = MockSettings.LIMITS[name]
            try:
                value = float(variable.get().strip().replace(",", "."))
                valid = low <= value <= high and (name != "chunk_samples" or value == int(value))
            except ValueError:
                valid = False
            if valid:
                setattr(self._mock, name, type(getattr(self._mock, name))(value))
            self._mock_entries[name].config(foreground=theme.TEXT if valid else theme.DANGER)
        if self._save_job is not None:
            self.after_cancel(self._save_job)
        self._save_job = self.after(_SAVE_DELAY_MS, self._save_mock)

    def flush(self) -> None:
        """Save at once what was changed a moment ago (the program is closing)."""
        if self._save_job is not None:
            self.after_cancel(self._save_job)
            self._save_mock()

    def _save_mock(self) -> None:
        self._save_job = None
        user_settings.save_section(_MOCK_SETTINGS, self._mock.values())

    def _pair(self, parent: ttk.Frame, key: str, value: str, colour: str | None = None) -> None:
        row = ttk.Frame(parent, style="Card.TFrame")
        row.pack(side="top", fill="x", pady=1)
        ttk.Label(row, text=key, style="Card.TLabel", foreground=theme.MUTED, font=theme.mono(9),
                  width=30).pack(side="left")
        ttk.Label(row, text=value, style="Card.TLabel", foreground=colour or theme.TEXT,
                  font=theme.mono(9)).pack(side="left")

    @staticmethod
    def _clear(frame: ttk.Frame) -> None:
        for child in frame.winfo_children():
            child.destroy()

    def show(self, system: SystemConfig, source_note: str) -> None:
        for frame in (self._source, self._connection, self._limits, self._durations, self._folders):
            self._clear(frame)
        self._pair(self._source, "File", str(system.source_path) if system.source_path else "none - defaults",
                   theme.ACCENT if system.source_path else theme.WARNING)
        ttk.Label(self._source, text=source_note, style="Card.TLabel", foreground=theme.MUTED,
                  font=theme.sans(9), wraplength=520, justify="left").pack(side="top", anchor="w", pady=(6, 0))
        connection = system.connection
        self._pair(self._connection, "Port", connection.port, theme.ACCENT)
        self._pair(self._connection, "Baud rate", f"{connection.baudrate}")
        self._pair(self._connection, "Reply timeout", f"{connection.timeout_s:g} s")
        for f in fields(system.hardware_limits):
            name, unit = _LIMIT_NAMES.get(f.name, (f.name, ""))
            self._pair(self._limits, name, f"{getattr(system.hardware_limits, f.name):g} {unit}".strip())
        for command, ms in system.event_durations_ms.items():
            self._pair(self._durations, command, f"{ms:g} ms")
        results = self._results_dir()
        self._folder_row("Results", results)
        self._folder_row("Saved typed values", user_settings.SETTINGS_FILE.parent)

    def _folder_row(self, name: str, path: Path) -> None:
        row = ttk.Frame(self._folders, style="Card.TFrame")
        row.pack(side="top", fill="x", pady=2)
        ttk.Label(row, text=name, style="Card.TLabel", foreground=theme.MUTED, font=theme.mono(9),
                  width=20).pack(side="left")
        ttk.Button(row, text="Open", style="Small.TButton", command=lambda: self._open(path)).pack(side="right")
        ttk.Label(row, text=str(path), style="Card.TLabel", font=theme.mono(9)).pack(side="left")

    def _open(self, path: Path) -> None:
        try:
            open_folder(path)
        except OSError as e:
            messagebox.showerror("Cannot open the folder", f"{path}\n\n{english_error(e)}", parent=self)
