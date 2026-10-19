import colorsys

import tyro

from src.rendering.drawer import Drawer
from src.rendering.students import draw_coarse_student, draw_fine_student
from src.rendering.teacher import draw_donut


def main():
    """
    Draw simple examples.
    """

    CODES = [
        "SI",
        "SV",
        "SK",
        "SQ",
        "SA",
        "SAV",
        "SO",
        "CI",
        "CV",
        "CK",
        "CQ",
        "CA",
        "CAV",
        "CO",
        "MI",
        "MX",
        "MO",
    ]

    KINDS_HSV = {
        "S": (0.61, 0.25, 0.8),
        "C": (0.94, 0.25, 0.8),
        "M": (0.29, 0.25, 0.8),
    }
    hsv_theme = {
        (-1, "IMG"): (0.03, 0.7, 0.8),
        (-1, "EMB"): (0.03, 0.35, 0.8),
        (-1, "INP"): (0.6, 0.5, 0.5),
        (-1, "OUT"): (0.6, 0.5, 0.5),
    }
    hsv_theme |= {(-1, f"{c}{l}"): KINDS_HSV[c[0]] for c in CODES for l in range(4)}

    theme = {k: colorsys.hsv_to_rgb(*v) for k, v in hsv_theme.items()}

    drawer = Drawer(7560, 750 + 640 * 1 + 110)
    draw_donut(
        drawer,
        ["Question"],
        "Answer",
        {},
        theme=theme,
        legends=False,
    )
    drawer.save("./outputs/donut.pdf")

    drawer = Drawer(7560, 750 + 640 * 5 + 110 + 180)
    draw_donut(
        drawer,
        ["When", "did", "it", "happen", "?"],
        "Wednes",
        {},
        theme=theme,
    )
    drawer.save("./outputs/donut_long.pdf")

    theme = {
        "self": colorsys.hsv_to_rgb(*KINDS_HSV["S"]),
        "cross": colorsys.hsv_to_rgb(*KINDS_HSV["C"]),
        "mlp": colorsys.hsv_to_rgb(*KINDS_HSV["M"]),
    }

    drawer = Drawer(1800, 420)
    draw_coarse_student(
        drawer,
        {0: ["mlp"], 1: ["cross"], 2: [], 3: ["self", "cross"]},
        theme=theme,
        striped={(0, "mlp")},
    )
    drawer.save("./outputs/pruning_coarse.pdf")

    drawer = Drawer(1800, 420)
    draw_fine_student(
        drawer,
        {
            0: {"mlp": None},
            1: {"self": [2, 4], "cross": [1, 6, 11]},
            2: {"self": [3]},
            3: {"self": [1, 2, 5, 6, 7, 11], "cross": [4, 7, 8, 9, 10, 11]},
        },
        theme=theme,
        striped={(0, "mlp")},
    )
    drawer.save("./outputs/pruning_heads.pdf")


if __name__ == "__main__":
    tyro.cli(main)
