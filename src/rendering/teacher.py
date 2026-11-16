from collections.abc import Mapping, Sequence

from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch

from src.rendering.drawer import Color, Drawer
from src.rendering.primitives import K45, draw_block, draw_rect, draw_swin_embedding


def tex_key(
    key: str,
    layer: int | None = None,
):
    if layer is None:
        return rf"$\textrm{{{key}}}$"
    return rf"$\textrm{{{key}}}_{{{layer}}}$"


def draw_donut(
    drawer: Drawer,
    inputs: Sequence[str],
    outputs: Sequence[str] | str,
    colors: Mapping[tuple[int, str], Color],
    *,
    theme: Mapping[tuple[int, str], Color],
    split_io: bool = True,
    frames: bool = True,
    group_gap: float = 50,
    legends: bool = True,
    frame_alpha: float = 1.0,
):
    gap = 15
    io_gap = 20
    nb_layers = 4
    s = 40
    s_arm = 10 + gap * K45
    margin = 50
    io_w = 260
    img_h = 400
    emb_h = 240
    bar_h = 80
    row_h = 600
    row_gap = 40
    y_k, y_q = 220, 440
    label_h = 110
    # sub = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

    nb_tokens = len(inputs)
    if isinstance(outputs, str):
        outputs = list(inputs[1:]) + [outputs]

    spec = [("SI", 90), ("SK", 180), ("SA", 150), ("SAV", 90), ("SO", 90)]
    spec += [("CI", 90)] if split_io else []
    spec += [("EM", 40), ("CK", 180), ("CA", 150), ("CAV", 90), ("CO", 90)]
    spec += [("MI", 90)] if split_io else []
    spec += [("MX", 140), ("MO", 90)]
    boundary = 0 if split_io else group_gap

    xs: dict[str, tuple[float, float]] = {}
    x: float = 0
    for code, w in spec:
        xs[code] = (x, x + w)
        x += w + (boundary if code in ("SO", "CO", "MO") else gap)
    layer_w = x
    xs["SQ"] = xs["SK"]
    xs["SV"] = (xs["SK"][0], xs["SA"][1])
    xs["CQ"] = (xs["EM"][0], xs["CK"][1])
    xs["CV"] = (xs["CK"][0], xs["CA"][1])

    def stem(src: str, dst: str) -> float:
        return xs[dst][0] - gap - xs[src][1]

    x0 = margin + io_w + io_gap
    x1 = x0 + (nb_layers - 1) * layer_w + xs["MO"][1]
    emb_y = margin + img_h + io_gap
    tops = [emb_y + emb_h + 2 * gap + t * (row_h + row_gap) for t in range(nb_tokens)]
    notch_x = x0 + 300

    if frames:
        groups = [
            ("Self-Attn", "SI", "SO", "SV"),
            ("Cross-Attn", "CI" if split_io else "EM", "CO", "CV"),
            ("MLP", "MI" if split_io else "MX", "MO", "MX"),
        ]
        pad = 0 if split_io else group_gap / 2 - 5
        for l in range(nb_layers):
            for name, first, last, ref in groups:
                fx0 = x0 + l * layer_w + xs[first][0] - pad
                fx1 = x0 + l * layer_w + xs[last][1] + pad
                fy0 = tops[0] - gap
                fy1 = tops[-1] + row_h + label_h
                tint = tuple(1 - 0.45 * (1 - c) for c in to_rgb(theme[(-1, f"{ref}{l}")]))
                drawer.ax.add_patch(
                    FancyBboxPatch(
                        (fx0, fy0),
                        fx1 - fx0,
                        fy1 - fy0,
                        boxstyle=f"round,pad=0,rounding_size={0 if split_io else 25}",
                        facecolor=tint,
                        edgecolor="none",
                        alpha=frame_alpha,
                    )
                )
                drawer.ax.text(
                    (fx0 + fx1) / 2,
                    fy1 - label_h / 2,
                    f"{name} {l}",
                    ha="center",
                    va="center",
                    fontsize=70 * drawer.pt_per_unit,
                )

        by = tops[-1] + row_h + label_h
        layer_tick = (label_h / 2, "black")
        sub_tick = (label_h / 4, "#888888")
        ticks = [(x0 + xs["SI"][0] - pad, *layer_tick)]
        for l in range(nb_layers):
            L = x0 + l * layer_w
            ticks += [
                (L + (xs["SO"][1] + xs[groups[1][1]][0]) / 2, *sub_tick),
                (L + (xs["CO"][1] + xs[groups[2][1]][0]) / 2, *sub_tick),
                (
                    L + (xs["MO"][1] + layer_w + xs["SI"][0]) / 2 if l < nb_layers - 1 else L + xs["MO"][1] + pad,
                    *layer_tick,
                ),
            ]
        drawer.ax.plot(
            [ticks[0][0], ticks[-1][0]],
            [by, by],
            color="black",
            linewidth=4 * drawer.pt_per_unit,
            solid_capstyle="projecting",
        )
        for tx, th, tc in ticks:
            drawer.ax.plot(
                [tx, tx],
                [by, by - th],
                color=tc,
                linewidth=4 * drawer.pt_per_unit,
                solid_capstyle="butt",
            )

    draw_block(
        drawer,
        (x0, margin, x1 - x0, img_h),
        colors.get((-1, "IMG"), theme[(-1, "IMG")]),
        title="Image",
        bottom=[(notch_x, 80, 0)],
        gap=io_gap,
        fontsize=300,
    )

    draw_swin_embedding(
        drawer,
        (x0, emb_y, x1 - x0, emb_h),
        colors.get((-1, "EMB"), theme[(-1, "EMB")]),
        title="Swin embedding",
        notch_top=(notch_x, 80),
        drops=[x0 + l * layer_w + xs["EM"][0] for l in range(nb_layers)],
        drop_w=xs["EM"][1] - xs["EM"][0],
        drop_bottom=tops[-1] + y_k + 2 * s,
        drop_tips=[(top + s, s) for top in tops] + [(top + y_k + s, s) for top in tops],
        gap=gap,
        fontsize=140,
    )

    for t, top in enumerate(tops):
        yv, yk, yq = top + s, top + y_k + s, top + y_q + s
        ym = top + row_h / 2
        ya = top + row_h - s_arm

        draw_block(
            drawer,
            (margin, top, io_w, row_h),
            colors.get((t, "INP"), theme[(-1, "INP")]),
            title=inputs[t],
            right=[(ym, s, 0)],
            gap=io_gap,
            fontsize=120,
            rotation=90,
        )

        for l in range(nb_layers):
            L = x0 + l * layer_w
            last = l == nb_layers - 1
            mo_right: list[tuple[float, float, float]]
            if last:
                mo_right = [(ym, s, 0)] if outputs[t] else []
            else:
                mo_right = [] if split_io else [(ym, s, layer_w - gap - xs["MO"][1])]

            blocks: list[
                tuple[str, float, float, list[tuple[float, float]], list[tuple[float, float, float]], int, float]
            ] = [
                (
                    "SI",
                    top,
                    row_h,
                    [(ym, s)] if l == 0 or not split_io else [],
                    [(yv, s, 0), (yk, s, 0), (yq, s, 0), (ya, s_arm, stem("SI", "SO"))],
                    90,
                    (ym + s + ya) / 2,
                ),
                ("SV", top, bar_h, [(yv, s)], [(yv, s, 0)], 0, yv),
                ("SK", top + y_k, bar_h, [(yk, s)], [(yk, s, 0)], 0, yk),
                ("SQ", top + y_q, bar_h, [(yq, s)], [(yq, s, 0)], 0, yq),
                (
                    "SA",
                    top + y_k,
                    y_q + bar_h - y_k,
                    [(yk, s), (yq, s)],
                    [(yk, s, 0)],
                    0,
                    top + (y_k + bar_h + y_q) / 2,
                ),
                ("SAV", top, y_q + bar_h, [(yv, s), (yk, s)], [(yv, s, 0)], 90, top + (y_k + y_q) / 2 + bar_h),
                (
                    "SO",
                    top,
                    row_h,
                    [(yv, s), (ya, s_arm)],
                    [] if split_io else [(yq, s, stem("SO", "CQ")), (ya, s_arm, stem("SO", "CO"))],
                    90,
                    ym,
                ),
            ]
            if split_io:
                blocks += [
                    ("CI", top, row_h, [], [(yq, s, stem("CI", "CQ")), (ya, s_arm, stem("CI", "CO"))], 90, ym - s),
                ]
            blocks += [
                ("CV", top, bar_h, [(yv, s)], [(yv, s, 0)], 0, yv),
                ("CK", top + y_k, bar_h, [(yk, s)], [(yk, s, 0)], 0, yk),
                ("CQ", top + y_q, bar_h, [(yq, s)], [(yq, s, 0)], 0, yq),
                (
                    "CA",
                    top + y_k,
                    y_q + bar_h - y_k,
                    [(yk, s), (yq, s)],
                    [(yk, s, 0)],
                    0,
                    top + (y_k + bar_h + y_q) / 2,
                ),
                ("CAV", top, y_q + bar_h, [(yv, s), (yk, s)], [(yv, s, 0)], 90, top + (y_k + y_q) / 2 + bar_h),
                (
                    "CO",
                    top,
                    row_h,
                    [(yv, s), (ya, s_arm)],
                    [] if split_io else [(ym, s, stem("CO", "MX")), (ya, s_arm, stem("CO", "MO"))],
                    90,
                    ym,
                ),
            ]
            if split_io:
                blocks += [
                    (
                        "MI",
                        top,
                        row_h,
                        [],
                        [(ym, s, stem("MI", "MX")), (ya, s_arm, stem("MI", "MO"))],
                        90,
                        (top + ym - s) / 2 + 20,
                    ),
                ]
            blocks += [
                ("MX", top + 50, row_h - 110, [(ym, s)], [(ym, s, 0)], 90, ym),
                ("MO", top, row_h, [(ym, s), (ya, s_arm)], mo_right, 90, (top + ym - s) / 2 + 20),
            ]

            for code, y, h, left, right, rotation, ty in blocks:
                a, b = L + xs[code][0], L + xs[code][1]
                draw_block(
                    drawer,
                    (a, y, b - a, h),
                    colors.get((t, f"{code}{l}"), theme[(-1, f"{code}{l}")]),
                    left=left,
                    right=right,
                    gap=io_gap if code == "MO" and last else gap,
                )
                notch_near_text = any(abs(z - ty) < s for z, _ in left)
                drawer.ax.text(
                    (a + b) / 2 + (s / 2 if notch_near_text else 0),
                    ty,
                    tex_key(code, l),
                    ha="center",
                    va="center",
                    rotation=rotation,
                    fontsize=56 * drawer.pt_per_unit,
                    fontweight="bold",
                )

        if outputs[t]:
            draw_block(
                drawer,
                (x1 + io_gap, top, io_w, row_h),
                colors.get((t, "OUT"), theme[(-1, "OUT")]),
                title=outputs[t],
                left=[(ym, s)],
                gap=io_gap,
                fontsize=120,
                rotation=90,
            )

    if legends:
        items = [
            ("Question", colors.get((0, "INP"), theme[(-1, "INP")])),
            ("Image", colors.get((-1, "IMG"), theme[(-1, "IMG")])),
            ("Answer", colors.get((nb_tokens - 1, "OUT"), theme[(-1, "OUT")])),
        ]
        box_w, box_h, box_gap = 600, 140, 30
        lx = drawer.width / 2 - (len(items) * box_w + (len(items) - 1) * box_gap) / 2
        ly = tops[-1] + row_h + (label_h if frames else 0) + 40
        for name, color in items:
            draw_rect(drawer, (lx, ly, box_w, box_h), color, title=name, fontsize=70)
            lx += box_w + box_gap
