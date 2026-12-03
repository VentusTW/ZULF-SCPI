"""The OpenGL (vispy) scene of the 3D view: the transients as one surface or as separate
traces in a box with grid and numbers - x (time or frequency) to the right, the transient number in depth, the
value as the height."""

from __future__ import annotations

import math
import tkinter as tk
from dataclasses import dataclass

import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator
from vispy import app, scene

from zulf_nmr.gui.vtk_viewer import surface_faces
from zulf_nmr.utils.visualization import plot_style

X_HALF = 5.0
Y_HALF = 3.5
Z_HEIGHT = 4.0
START_ELEVATION = 20.0
START_AZIMUTH = 30.0
START_SCALE = 11.0
FOV_DEG = 30.0
ZOOM_LIMITS = (0.3, 20.0)
NUMBERS_BAND_PX = 18
LABEL_GAP = 0.45
LINE_WIDTH = 2


@dataclass
class Traces:
    """What to draw: one (x, values) pair per transient, all within x_range."""

    numbers: list[int]
    lines: list[tuple[np.ndarray, np.ndarray]]
    x_range: tuple[float, float]
    z_range: tuple[float, float]
    x_label: str
    z_label: str


def _ticks(low: float, high: float, count: int, integer: bool = False) -> list[float]:
    if high <= low:
        return [low]
    values = MaxNLocator(count, integer=integer).tick_values(low, high)
    return [float(v) for v in values if low - 1e-9 <= v <= high + 1e-9]


def _scaled(values: np.ndarray, low: float, high: float, start: float, size: float) -> np.ndarray:
    return start + (values - low) * (size / (high - low or 1.0))


class TraceScene:
    """A vispy canvas inside a Tk frame. Dragging turns it, the wheel zooms it."""

    def __init__(self, parent: tk.Misc) -> None:
        app.use_app("tkinter")
        self.canvas = scene.SceneCanvas(parent=parent, keys=None, bgcolor=plot_style.PANEL,
                                        config={"samples": 4, "depth_size": 24})
        self.widget = self.canvas.native
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.TurntableCamera(elevation=START_ELEVATION, azimuth=START_AZIMUTH,
                                                 fov=FOV_DEG, center=(0.0, 0.0, Z_HEIGHT / 2.4),
                                                 scale_factor=START_SCALE)
        self._root = scene.Node(parent=self.view.scene)
        self._marks: dict[str, list[tuple[float, np.ndarray]]] = {}
        self._label_visual = None

    def clear(self) -> None:
        self._root.parent = None
        self._root = scene.Node(parent=self.view.scene)
        self._marks = {}
        self._label_visual = None
        self.canvas.update()

    def draw(self, traces: Traces, colours: np.ndarray, heights, style: str) -> None:
        """style: "Surface" (traces of equal length), "Lines" or "Waterfall". colours: RGBA
        per trace; heights: for a surface, RGBA of positions 0..1 up the box, or None to
        colour it by trace."""
        self.clear()
        self.canvas.bgcolor = plot_style.PANEL
        first, last = traces.numbers[0], traces.numbers[-1]
        self._draw_box(traces, first, last)
        if style == "Surface":
            self._draw_surface(traces, colours, heights, first, last)
            return
        self._draw_traces(traces, colours.astype(np.float32), first, last, style == "Waterfall")

    def _positions(self, traces: Traces, first: int, last: int) -> list[np.ndarray]:
        result = []
        for number, (x, values) in zip(traces.numbers, traces.lines):
            depth = 0.0 if first == last else -Y_HALF + 2 * Y_HALF * (number - first) / (last - first)
            result.append(np.column_stack([
                _scaled(x, *traces.x_range, -X_HALF, 2 * X_HALF), np.full(len(x), depth),
                _scaled(values, *traces.z_range, 0.0, Z_HEIGHT)]).astype(np.float32))
        return result

    def _draw_surface(self, traces: Traces, colours: np.ndarray, heights, first: int, last: int) -> None:
        vertices = np.concatenate(self._positions(traces, first, last))
        if heights is None:
            colours = np.repeat(colours, len(traces.lines[0][0]), axis=0)
        else:
            colours = heights(vertices[:, 2] / Z_HEIGHT)
        colours = colours.astype(np.float32)
        faces = surface_faces(len(traces.lines), len(traces.lines[0][0])).astype(np.uint32)
        mesh = scene.visuals.Mesh(vertices=vertices, faces=faces, vertex_colors=colours, parent=self._root)
        mesh.set_gl_state("opaque", depth_test=True, cull_face=False)

    def _draw_traces(self, traces: Traces, colours: np.ndarray, first: int, last: int, filled: bool) -> None:
        positions = self._positions(traces, first, last)
        sizes = [len(p) for p in positions]
        joined = np.concatenate(positions)
        connect = np.ones(len(joined), dtype=bool)
        connect[np.cumsum(sizes) - 1] = False
        scene.visuals.Line(pos=joined, color=np.repeat(colours, sizes, axis=0), connect=connect,
                           method="gl", width=LINE_WIDTH, antialias=True, parent=self._root)
        if not filled:
            return
        base = joined.copy()
        base[:, 2] = 0.0
        vertices = np.concatenate([joined, base])
        index = np.flatnonzero(connect).astype(np.uint32)
        below = index + len(joined)
        faces = np.concatenate([np.column_stack([index, below, index + 1]),
                                np.column_stack([index + 1, below, below + 1])])
        fill = np.repeat(colours, sizes, axis=0)
        fill[:, 3] = 0.3
        mesh = scene.visuals.Mesh(vertices=vertices, faces=faces, vertex_colors=np.concatenate([fill, fill]),
                                  parent=self._root)
        mesh.set_gl_state("translucent", depth_test=False, cull_face=False)

    def _draw_box(self, traces: Traces, first: int, last: int) -> None:
        x_ticks = _ticks(*traces.x_range, 8)
        z_ticks = _ticks(*traces.z_range, 5)
        numbers = _ticks(first, last, 8, integer=True)
        x_at = _scaled(np.asarray(x_ticks), *traces.x_range, -X_HALF, 2 * X_HALF)
        z_at = _scaled(np.asarray(z_ticks), *traces.z_range, 0.0, Z_HEIGHT)
        y_at = [0.0 if first == last else -Y_HALF + 2 * Y_HALF * (n - first) / (last - first) for n in numbers]
        segments: list[tuple] = []
        for x in x_at:
            segments += [(x, -Y_HALF, 0), (x, Y_HALF, 0), (x, Y_HALF, 0), (x, Y_HALF, Z_HEIGHT)]
        for y in y_at:
            segments += [(-X_HALF, y, 0), (X_HALF, y, 0), (-X_HALF, y, 0), (-X_HALF, y, Z_HEIGHT)]
        for z in z_at:
            segments += [(-X_HALF, Y_HALF, z), (X_HALF, Y_HALF, z), (-X_HALF, -Y_HALF, z), (-X_HALF, Y_HALF, z)]
        scene.visuals.Line(pos=np.array(segments, dtype=np.float32), connect="segments", method="gl",
                           color=to_rgba(plot_style.GRID), parent=self._root)
        front = -Y_HALF - LABEL_GAP
        self._text([f"{v:g}" for v in x_ticks], [(x, front, 0) for x in x_at], plot_style.MUTED, 8)
        self._text([f"{int(n)}" for n in numbers], [(X_HALF + LABEL_GAP, y, 0) for y in y_at], plot_style.MUTED, 8)
        self._text([f"{v:g}" for v in z_ticks], [(-X_HALF - LABEL_GAP, -Y_HALF, z) for z in z_at],
                   plot_style.MUTED, 8)
        self._text([traces.x_label, "Transient", traces.z_label],
                   [(0, front - 1.0, 0), (X_HALF + 1.6, 0, 0), (-X_HALF - LABEL_GAP, -Y_HALF, Z_HEIGHT + 0.5)],
                   plot_style.TEXT, 10)
        self._marks = {"x": [(v, np.array([x, front, 0.0])) for v, x in zip(x_ticks, x_at)],
                       "y": [(v, np.array([-X_HALF - LABEL_GAP, -Y_HALF, z])) for v, z in zip(z_ticks, z_at)]}

    def _text(self, labels: list[str], positions: list[tuple], colour: str, size: int) -> None:
        text = scene.visuals.Text(labels, pos=np.array(positions, dtype=np.float32), color=colour,
                                  font_size=size, parent=self._root)
        text.set_gl_state("translucent", depth_test=False)
        self._label_visual = text

    def numbers_at(self, axis: str, pointer: tuple[float, float]) -> tuple[float, np.ndarray] | None:
        """(value, unit direction of the axis on the screen) when pointer (pixels) is over
        the numbers of the axis, however the box is turned; else None. axis: "x" (time or
        frequency) or "y" (the value, drawn upwards)."""
        marks = self._marks.get(axis, [])
        if len(marks) < 2 or self._label_visual is None:
            return None
        points = np.array([position for _, position in marks])
        mapped = self._label_visual.get_transform("visual", "canvas").map(points)
        screen = mapped[:, :2] / mapped[:, 3:]
        direction = screen[-1] - screen[0]
        length = math.hypot(*direction)
        if length < 1:
            return None
        direction /= length
        offsets = np.asarray(pointer[:2]) - screen[0]
        along = float(offsets @ direction)
        across = abs(float(offsets[0] * direction[1] - offsets[1] * direction[0]))
        if across > NUMBERS_BAND_PX or not -0.1 * length <= along <= 1.1 * length:
            return None
        places = (screen - screen[0]) @ direction
        values = [v for v, _ in marks]
        return float(np.interp(along, places, values)), direction

    def turn(self, elevation: float, azimuth: float) -> None:
        camera = self.view.camera
        camera.elevation = max(-90.0, min(90.0, camera.elevation + elevation))
        camera.azimuth = camera.azimuth + azimuth

    def zoom(self, factor: float) -> None:
        camera = self.view.camera
        scale = camera.scale_factor / factor
        camera.scale_factor = max(START_SCALE / ZOOM_LIMITS[1], min(START_SCALE / ZOOM_LIMITS[0], scale))

    def start_view(self, front: bool = False) -> None:
        """The first view; front=True looks straight at one trace, as at a 2D plot."""
        camera = self.view.camera
        camera.fov = 0.0 if front else FOV_DEG
        camera.elevation = 0.0 if front else START_ELEVATION
        camera.azimuth = 0.0 if front else START_AZIMUTH
        camera.scale_factor = START_SCALE

    def render(self) -> np.ndarray:
        return self.canvas.render()

    def close(self) -> None:
        self.widget.tkExpose = lambda *_args: None
        self.canvas.close()
