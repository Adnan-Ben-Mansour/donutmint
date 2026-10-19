from collections.abc import Mapping

from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

from src.rendering.drawer import Drawer


def draw_fine_student(
    drawer: Drawer,
    kept: dict[int, dict[str, list[int] | None]],
    *,
    theme: Mapping[str, tuple[float, float, float] | str],
    striped: set[tuple[int, str]] | None = None,
    nb_heads: int | None = 16,
):
    margin = 10
    col_w = 100
    block_h = 400
    gap = 20
    radius = 25
    period = 22
    font = 38
    pt = drawer.pt_per_unit
    kinds = ["self", "cross", "mlp"]
    striped = striped or set()
    row_h = block_h / nb_heads if nb_heads else block_h

    for l in range(4):
        bx = margin + l * (3 * col_w + gap)
        by = margin

        clip = FancyBboxPatch(
            (bx, by),
            3 * col_w,
            block_h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor="none",
            edgecolor="none",
        )
        drawer.ax.add_patch(clip)

        grid: list[tuple[list[float], list[float]]] = [([bx + c * col_w] * 2, [by, by + block_h]) for c in (1, 2)]
        if nb_heads:
            grid += [([bx, bx + 3 * col_w], [by + r * row_h] * 2) for r in range(1, nb_heads)]
        for xs, ys in grid:
            (line,) = drawer.ax.plot(xs, ys, color="black", alpha=0.2, linewidth=2 * pt)
            line.set_clip_path(clip)

        for kind, heads in kept.get(l, {}).items():
            x = bx + kinds.index(kind) * col_w
            cells: list[tuple[float, float]]
            if heads is None:
                cells = [(by, block_h)]
            else:
                cells = [(by + r * row_h, row_h) for r in heads]

            for y, h in cells:
                if (l, kind) in striped:
                    yy = y
                    while yy < y + h + col_w:
                        stripe = Polygon(
                            [
                                (x, yy),
                                (x + col_w, yy - col_w),
                                (x + col_w, yy - col_w + period / 2),
                                (x, yy + period / 2),
                            ],
                            closed=True,
                            facecolor=theme[kind],
                            edgecolor="none",
                        )
                        drawer.ax.add_patch(stripe)
                        stripe.set_clip_path(clip)
                        yy += period

                cell = Rectangle(
                    (x, y),
                    col_w,
                    h,
                    facecolor="none" if (l, kind) in striped else theme[kind],
                    edgecolor="black",
                    linewidth=2.5 * pt,
                    joinstyle="miter",
                )
                drawer.ax.add_patch(cell)
                cell.set_clip_path(clip)

        drawer.ax.add_patch(
            FancyBboxPatch(
                (bx, by),
                3 * col_w,
                block_h,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor="none",
                edgecolor="black",
                linewidth=6 * pt,
            )
        )

    lx = margin + 4 * (3 * col_w + gap) + 20
    for i, (kind, name) in enumerate([("self", "Self-Attention"), ("cross", "Cross-Attention"), ("mlp", "MLP")]):
        ly = margin + block_h / 2 + (i - 1) * 75
        drawer.ax.add_patch(
            Rectangle(
                (lx, ly - 22.5),
                45,
                45,
                facecolor=theme[kind],
                edgecolor="black",
                linewidth=2.5 * pt,
            )
        )
        drawer.ax.text(lx + 65, ly, name, ha="left", va="center", fontsize=font * pt)


def draw_coarse_student(
    drawer: Drawer,
    kept: dict[int, list[str]],
    *,
    theme: Mapping[str, tuple[float, float, float] | str],
    striped: set[tuple[int, str]] | None = None,
):
    draw_fine_student(
        drawer,
        {l: {kind: None for kind in kinds} for l, kinds in kept.items()},
        theme=theme,
        striped=striped,
        nb_heads=None,
    )
