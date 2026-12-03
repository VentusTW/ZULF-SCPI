"""3D view of transients in its own VTK window, run as a separate process.

The main program saves the traces it shows to a temporary .npz file (save_traces) and
starts this viewer on it (launch). VTK so has its own event loop and can neither block
nor crash the main window. Drag turns the plot, the wheel zooms, the middle button
moves it, "r" shows everything again."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

VIEWER_ARGUMENT = "--vtk-viewer"
SCREENSHOT_ARGUMENT = "--screenshot"
BOX = (10.0, 7.0, 4.0)
WINDOW_SIZE = (1300, 850)
FILL_OPACITY = 0.3
BACKGROUND = (0.067, 0.11, 0.188)
FOREGROUND = (0.886, 0.91, 0.941)
COLOUR_STEPS = 256
LINE_WIDTH = 2


def save_traces(numbers: list[int], lines: list[tuple[np.ndarray, np.ndarray]], x_label: str, z_label: str,
                title: str, colours: np.ndarray, heights, style: str) -> Path:
    """Write what to show to a new temporary file; the viewer deletes it after reading."""
    handle, name = tempfile.mkstemp(prefix="zulf_3d_", suffix=".npz")
    os.close(handle)
    scale = np.empty((0, 4)) if heights is None else heights(np.linspace(0.0, 1.0, COLOUR_STEPS))
    np.savez(name, numbers=np.asarray(numbers), sizes=np.asarray([len(x) for x, _ in lines]),
             x=np.concatenate([x for x, _ in lines]), values=np.concatenate([v for _, v in lines]),
             x_label=x_label, z_label=z_label, title=title, colours=colours, scale=scale, style=style)
    return Path(name)


def command(path: Path) -> list[str]:
    """How to start the viewer: the program itself (.exe) or Python with this package."""
    if getattr(sys, "frozen", False):
        return [sys.executable, VIEWER_ARGUMENT, str(path)]
    return [sys.executable, "-m", "zulf_nmr.gui", VIEWER_ARGUMENT, str(path)]


def launch(path: Path) -> subprocess.Popen:
    root = Path(__file__).resolve().parents[2]
    return subprocess.Popen(command(path), cwd=None if getattr(sys, "frozen", False) else root)


def _geometry(data: dict) -> tuple[np.ndarray, np.ndarray, tuple]:
    """(points in the box, trace index of every point, data bounds x0 x1 n0 n1 z0 z1)."""
    numbers, sizes, x, values = data["numbers"], data["sizes"], data["x"], data["values"]
    first, last = float(numbers[0]), float(numbers[-1])
    low, high = float(values.min()), float(values.max())
    if high <= low:
        high = low + 1.0
    trace = np.repeat(np.arange(len(sizes)), sizes)
    depth = (numbers[trace] - first) / (last - first) if last > first else np.full(len(trace), 0.5)
    points = np.column_stack([
        (x - x.min()) / (np.ptp(x) or 1.0) * BOX[0], depth * BOX[1], (values - low) / (high - low) * BOX[2]
    ]).astype(np.float32)
    return points, trace, (float(x.min()), float(x.max()), first, last if last > first else first + 1, low, high)


def _cells(connectivity: np.ndarray, offsets: np.ndarray):
    from vtkmodules.util.numpy_support import numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonDataModel import vtkCellArray

    cells = vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(offsets.astype(np.int64), deep=True),
                  numpy_to_vtkIdTypeArray(connectivity.astype(np.int64), deep=True))
    return cells


def _actor(points: np.ndarray, scalars: np.ndarray, lookup, lines=None, triangles=None):
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkPolyData
    from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

    vtk_points = vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points, deep=True))
    poly = vtkPolyData()
    poly.SetPoints(vtk_points)
    if lines is not None:
        poly.SetLines(lines)
    if triangles is not None:
        poly.SetPolys(triangles)
    poly.GetPointData().SetScalars(numpy_to_vtk(scalars.astype(np.float32), deep=True))
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.SetLookupTable(lookup)
    mapper.SetScalarRange(*lookup.GetTableRange())
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetLighting(False)
    return actor


def surface_faces(count: int, length: int) -> np.ndarray:
    """Triangles joining each of `count` traces of `length` points with the next one."""
    index = np.arange(count * length).reshape(count, length)
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)])


def _lookup(colours: np.ndarray, low: float, high: float):
    from vtkmodules.vtkCommonCore import vtkLookupTable

    lookup = vtkLookupTable()
    lookup.SetNumberOfTableValues(len(colours))
    for i, colour in enumerate(colours):
        lookup.SetTableValue(i, *colour)
    lookup.SetTableRange(low, high)
    return lookup


def _surface_actor(data: dict, points: np.ndarray, scalars: np.ndarray, lookup):
    faces = surface_faces(len(data["sizes"]), int(data["sizes"][0]))
    return _actor(points, scalars, lookup,
                  triangles=_cells(faces.ravel(), np.arange(0, faces.size + 1, 3)))


def _trace_actors(data: dict, points: np.ndarray, trace: np.ndarray, lookup) -> list:
    """One polyline per trace; "Waterfall" adds a see-through wall under each (not joined)."""
    sizes = data["sizes"]
    scalars = trace
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    actors = [_actor(points, scalars, lookup, lines=_cells(np.arange(len(points)), offsets))]
    actors[0].GetProperty().SetLineWidth(LINE_WIDTH)
    if str(data["style"]) == "Waterfall":
        base = points.copy()
        base[:, 2] = 0.0
        both = np.concatenate([points, base])
        keep = np.ones(len(points), dtype=bool)
        keep[offsets[1:] - 1] = False
        index = np.flatnonzero(keep)
        below = index + len(points)
        faces = np.concatenate([np.column_stack([index, below, index + 1]),
                                np.column_stack([index + 1, below, below + 1])])
        walls = _actor(both, np.concatenate([scalars, scalars]), lookup,
                       triangles=_cells(faces.ravel(), np.arange(0, faces.size + 1, 3)))
        walls.GetProperty().SetOpacity(FILL_OPACITY)
        actors.append(walls)
    return actors


def _axes_actor(renderer, data: dict, bounds: tuple):
    from vtkmodules.vtkRenderingAnnotation import vtkCubeAxesActor

    axes = vtkCubeAxesActor()
    axes.SetBounds(0, BOX[0], 0, BOX[1], 0, BOX[2])
    axes.SetCamera(renderer.GetActiveCamera())
    axes.SetXAxisRange(bounds[0], bounds[1])
    axes.SetYAxisRange(bounds[2], bounds[3])
    axes.SetZAxisRange(bounds[4], bounds[5])
    axes.SetXTitle(str(data["x_label"]))
    axes.SetYTitle("Transient")
    axes.SetZTitle(str(data["z_label"]))
    axes.SetFlyModeToOuterEdges()
    axes.SetUse2DMode(True)
    axes.XAxisMinorTickVisibilityOff()
    axes.YAxisMinorTickVisibilityOff()
    axes.ZAxisMinorTickVisibilityOff()
    axes.DrawXGridlinesOn()
    axes.DrawYGridlinesOn()
    axes.DrawZGridlinesOn()
    axes.SetGridLineLocation(axes.VTK_GRID_LINES_FURTHEST)
    for i in range(3):
        axes.GetTitleTextProperty(i).SetColor(*FOREGROUND)
        axes.GetLabelTextProperty(i).SetColor(*FOREGROUND)
    for prop in (axes.GetXAxesLinesProperty(), axes.GetYAxesLinesProperty(), axes.GetZAxesLinesProperty(),
                 axes.GetXAxesGridlinesProperty(), axes.GetYAxesGridlinesProperty(),
                 axes.GetZAxesGridlinesProperty()):
        prop.SetColor(0.35, 0.45, 0.6)
    return axes


def build_window(data: dict, offscreen: bool = False):
    """The render window with the traces, axes and colour bar."""
    for plugin in ("vtkInteractionStyle", "vtkRenderingFreeType", "vtkRenderingOpenGL2"):
        importlib.import_module(f"vtkmodules.{plugin}")
    from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor
    from vtkmodules.vtkRenderingCore import vtkRenderer, vtkRenderWindow

    points, trace, bounds = _geometry(data)
    surface = str(data["style"]) == "Surface"
    by_height = len(data["scale"]) > 0
    colours, numbers = data["colours"], data["numbers"]
    by_trace = _lookup(colours, 0, max(len(colours) - 1, 1))
    if by_height:
        lookup = _lookup(data["scale"], bounds[4], bounds[5])
    else:
        positions = np.linspace(bounds[2], bounds[3], COLOUR_STEPS)
        nearest = np.searchsorted((numbers[:-1] + numbers[1:]) / 2, positions)
        lookup = _lookup(colours[nearest], bounds[2], bounds[3])

    renderer = vtkRenderer()
    renderer.SetBackground(*BACKGROUND)
    if surface:
        scalars, table = (data["values"], lookup) if by_height else (trace, by_trace)
        actors = [_surface_actor(data, points, scalars, table)]
    else:
        actors = _trace_actors(data, points, trace, by_trace)
    for actor in actors:
        renderer.AddActor(actor)
    renderer.AddActor(_axes_actor(renderer, data, bounds))
    bar = vtkScalarBarActor()
    bar.SetLookupTable(lookup)
    bar.SetTitle(str(data["z_label"]) if by_height else "Transient")
    bar.SetLabelFormat("{:.3g}" if by_height else "{:.0f}")
    bar.SetNumberOfLabels(6 if by_height else min(int(bounds[3] - bounds[2]) + 1, 6))
    bar.SetPosition(0.91, 0.25)
    bar.SetWidth(0.07)
    bar.SetHeight(0.5)
    bar.UnconstrainedFontSizeOn()
    for prop in (bar.GetTitleTextProperty(), bar.GetLabelTextProperty()):
        prop.SetFontSize(16)
        prop.ItalicOff()
        prop.ShadowOff()
    bar.GetTitleTextProperty().SetColor(*FOREGROUND)
    bar.GetLabelTextProperty().SetColor(*FOREGROUND)
    renderer.AddViewProp(bar)

    camera = renderer.GetActiveCamera()
    centre = (BOX[0] / 2, BOX[1] / 2, BOX[2] / 2)
    camera.SetFocalPoint(*centre)
    camera.SetViewUp(0, 0, 1)
    camera.SetPosition(centre[0] + 9, centre[1] - 17, centre[2] + 8)
    renderer.ResetCamera()
    camera.Zoom(1.1)

    window = vtkRenderWindow()
    window.SetOffScreenRendering(offscreen)
    window.SetMultiSamples(4)
    window.SetSize(*WINDOW_SIZE)
    window.AddRenderer(renderer)
    return window


def _screenshot(window, path: str) -> None:
    from vtkmodules.vtkIOImage import vtkPNGWriter
    from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter

    image = vtkWindowToImageFilter()
    image.SetInput(window)
    image.Update()
    writer = vtkPNGWriter()
    writer.SetFileName(path)
    writer.SetInputConnection(image.GetOutputPort())
    writer.Write()


def run(arguments: list[str]) -> None:
    """The viewer process: arguments = traces file [--screenshot picture.png]."""
    path = Path(arguments[0])
    with np.load(path, allow_pickle=False) as stored:
        data = {key: stored[key] for key in stored.files}
    if path.name.startswith("zulf_3d_"):
        path.unlink(missing_ok=True)
    picture = arguments[arguments.index(SCREENSHOT_ARGUMENT) + 1] if SCREENSHOT_ARGUMENT in arguments else None
    window = build_window(data, offscreen=picture is not None)
    window.SetWindowName(f"ZULF-SCPI 3D - {data['title']}")
    if picture is not None:
        window.Render()
        _screenshot(window, picture)
        return
    from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
    from vtkmodules.vtkRenderingCore import vtkRenderWindowInteractor

    interactor = vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    interactor.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
    window.Render()
    interactor.Initialize()
    interactor.Start()
