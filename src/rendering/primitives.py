import math
from collections.abc import Callable, Sequence

from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon, Rectangle

from src.rendering.drawer import Drawer

K45 = math.sqrt(2) - 1


def draw_rect(
    drawer: Drawer,
    xywh: tuple[float, float, float, float],
    color: tuple[float, float, float] | str,
    title: str | None = None,
    *,
    fontsize: float = 48,
    rotation: float = 0,
):
    x, y, width, height = xywh
    X, Y = x + width, y + height
    points = [(x, y), (X, y), (X, Y), (x, Y)]

    drawer.ax.add_patch(
        Polygon(
            points,
            closed=True,
            facecolor=color,
            edgecolor="black",
            linewidth=4 * drawer.pt_per_unit,
        )
    )

    if title:
        drawer.ax.text(
            x + width / 2,
            y + height / 2,
            title,
            ha="center",
            va="center",
            rotation=rotation,
            fontsize=fontsize * drawer.pt_per_unit,
        )


def draw_block(
    drawer: Drawer,
    xywh: tuple[float, float, float, float],
    color: tuple[float, float, float] | str,
    title: str | None = None,
    *,
    top: Sequence[tuple[float, float]] | None = None,
    right: Sequence[tuple[float, float, float]] | None = None,
    bottom: Sequence[tuple[float, float, float]] | None = None,
    left: Sequence[tuple[float, float]] | None = None,
    gap: float = 10,
    fontsize: float = 48,
    rotation: float = 0,
):
    x, y, width, height = xywh
    X, Y = x + width, y + height

    points = [(x, y)]
    if top is not None:
        for z, s in sorted(top):
            points += [(z - s, y), (z, y + s), (z + s, y)]
    points += [(X, y)]
    if right is not None:
        for z, s, h in sorted(right):
            s_male = s - gap * K45
            points += [
                (X, z - s_male),
                (X + h, z - s_male),
                (X + h + s_male, z),
                (X + h, z + s_male),
                (X, z + s_male),
            ]
    points += [(X, Y)]
    if bottom is not None:
        for z, s, h in sorted(bottom, reverse=True):
            s_male = s - gap * K45
            points += [
                (z + s_male, Y),
                (z + s_male, Y + h),
                (z, Y + h + s_male),
                (z - s_male, Y + h),
                (z - s_male, Y),
            ]
    points += [(x, Y)]
    if left is not None:
        for z, s in sorted(left, reverse=True):
            points += [(x, z + s), (x + s, z), (x, z - s)]

    drawer.ax.add_patch(
        Polygon(
            points,
            closed=True,
            facecolor=color,
            edgecolor="black",
            linewidth=4 * drawer.pt_per_unit,
        )
    )

    if title:
        drawer.ax.text(
            x + width / 2,
            y + height / 2,
            title,
            ha="center",
            va="center",
            rotation=rotation,
            fontsize=fontsize * drawer.pt_per_unit,
        )


def draw_swin_embedding(
    drawer: Drawer,
    xywh: tuple[float, float, float, float],
    color: tuple[float, float, float] | str,
    title: str | None = None,
    *,
    notch_top: tuple[float, float],
    drops: Sequence[float],
    drop_w: float,
    drop_bottom: float,
    drop_tips: Sequence[tuple[float, float]],
    gap: float = 10,
    fontsize: float = 48,
):
    x, y, width, height = xywh
    X, Y = x + width, y + height
    z, s = notch_top
    points = [(x, y), (z - s, y), (z, y + s), (z + s, y), (X, y), (X, Y)]

    for dx in sorted(drops, reverse=True):
        R = dx + drop_w
        points.append((R, Y))
        for z, s in sorted(drop_tips):
            m = s - gap * K45
            points += [(R, z - m), (R + m, z), (R, z + m)]
        points += [(R, drop_bottom), (dx, drop_bottom), (dx, Y)]
    points.append((x, Y))

    drawer.ax.add_patch(
        Polygon(
            points,
            closed=True,
            facecolor=color,
            edgecolor="black",
            linewidth=4 * drawer.pt_per_unit,
        )
    )

    if title:
        drawer.ax.text(
            x + width / 2,
            y + height / 2,
            title,
            ha="center",
            va="center",
            fontsize=fontsize * drawer.pt_per_unit,
        )


def draw_hbar(
    drawer: Drawer,
    xywh: tuple[float, float, float, float],
    cmap: Callable[[float], tuple[float, float, float] | str],
    vmin: float,
    vmax: float,
    title: str | None = None,
    *,
    n: int = 200,
    fontsize: float = 48,
    fmt: str = "{:g}",
):
    x, y, width, height = xywh
    dx = width / n
    drawer.ax.add_collection(
        PatchCollection(
            [Rectangle((x + i * dx, y), dx * 1.02, height) for i in range(n)],
            facecolors=[cmap((i + 0.5) / n) for i in range(n)],
            linewidth=0,
            antialiased=False,
        )
    )
    drawer.ax.add_patch(
        Rectangle((x, y), width, height, facecolor="none", edgecolor="black", linewidth=4 * drawer.pt_per_unit)
    )
    pad = 0.3 * fontsize
    font = fontsize * drawer.pt_per_unit
    if title:
        drawer.ax.text(x + width / 2, y - pad, title, ha="center", va="bottom", fontsize=font)
    drawer.ax.text(x, y + height + pad, fmt.format(vmin), ha="left", va="top", fontsize=font)
    drawer.ax.text(x + width, y + height + pad, fmt.format(vmax), ha="right", va="top", fontsize=font)
