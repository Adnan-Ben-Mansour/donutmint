import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from PIL.Image import Image

from src.rendering.drawer import Color, Drawer


def draw_image(
    drawer: Drawer,
    xywh: tuple[float, float, float, float],
    image: Image,
    grid: bool = True,
):
    x, y, w, h = xywh

    drawer.ax.imshow(
        image,
        extent=(x, x + w, y + h, y),
        aspect="auto",
    )

    if grid:
        n_cols = w / 32
        n_rows = h / 32

        xs = np.linspace(x, x + w, int(n_cols) + 1)
        ys = np.linspace(y, y + h, int(n_rows) + 1)

        segments = [[(xi, y), (xi, y + h)] for xi in xs] + [[(x, yi), (x + w, yi)] for yi in ys]

        drawer.ax.add_collection(LineCollection(segments, colors="white", linewidths=0.75, alpha=0.5))
        drawer.ax.add_collection(LineCollection(segments, colors="black", linewidths=0.5, alpha=1.0))


REF = TextPath((0, 0), "Xg", size=1).get_extents()


def draw_overlay(
    drawer: Drawer,
    xywh: tuple[float, float, float, float],
    patches: dict[tuple[int, int], Color],
    texts: dict[tuple[int, int], str],
    alpha: float = 0.5,
    fill: float = 0.8,
):
    x, y, w, h = xywh
    n_cols, n_rows = int(w / 32), int(h / 32)
    cw, ch = w / n_cols, h / n_rows

    rgba = np.zeros((n_rows, n_cols, 4))
    for (row, col), color in patches.items():
        has_alpha = isinstance(color, tuple) and len(color) == 4
        rgba[row, col] = to_rgba(color) if has_alpha else to_rgba(color, alpha)

    drawer.ax.imshow(
        rgba,
        extent=(x, x + w, y + h, y),
        aspect="auto",
        interpolation="nearest",
    )

    for (row, col), text in texts.items():
        text = text.strip()
        if not text:
            continue
        path = TextPath((0, 0), text, size=1)
        bb = path.get_extents()
        if bb.width <= 0:
            continue
        s = fill * min(ch / REF.height, cw / bb.width)
        tr = (
            Affine2D()
            .translate(-(bb.x0 + bb.x1) / 2, -(REF.y0 + REF.y1) / 2)
            .scale(s, -s)
            .translate(x + (col + 0.5) * cw, y + (row + 0.5) * ch)
        )
        drawer.ax.add_patch(PathPatch(path.transformed(tr), facecolor="black", edgecolor="black", linewidth=0.2))
