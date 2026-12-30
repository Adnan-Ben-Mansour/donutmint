import colorsys

import torch
import tyro

from src.interp.hyperdonut import HyperDonut
from src.models.donut import Donut
from src.rendering.drawer import Drawer
from src.rendering.primitives import draw_hbar
from src.rendering.teacher import draw_donut
from src.utils.config import instantiate_config


def main(
    n: int = 32,
    batch_size: int = 4,
    data_cfg: str = "./config/data/docvqa_validation.yaml",
):
    n_tokens = 1
    fontsize = 48
    text_h = 1.5 * fontsize
    bar_w, bar_h = 1400, 60

    diagram_bottom = 700 + 640 * n_tokens + 110
    bar_y = diagram_bottom + 40 + text_h
    height = bar_y + bar_h + text_h + 50

    drawer = Drawer(7560, height)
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

    dataset = instantiate_config(data_cfg)
    idxs = list(range(0, len(dataset), len(dataset) // n))[:n]
    assert len(idxs) == n, f"error: size of idxs {len(idxs)} != n={n}"
    batched_samples = [[dataset[idx] for idx in idxs[i : i + batch_size]] for i in range(0, n, batch_size)]

    all_modules = ["EMB", "INP", "OUT"] + [
        f"{code}{l}"
        for l in range(4)
        for code in [
            "SI",
            "SQ",
            "SK",
            "SV",
            "SA",
            "SAV",
            "SO",
            "CI",
            "CQ",
            "CK",
            "CV",
            "CA",
            "CAV",
            "CO",
            "MI",
            "MX",
            "MO",
        ]
    ]

    hdonut = HyperDonut(Donut())
    hdonut.set_hooks(all_modules)

    rms_per_key: dict[str, list[torch.Tensor]] = {}
    for samples in batched_samples:
        predicted, perplexities, positions = hdonut.model.forward_prompt(samples, "first")
        print(predicted, perplexities)

        batch = torch.arange(len(samples))
        for key, v in hdonut.cache.items():
            assert len(v) == 1, f"{key}: {len(v)} appels au lieu de 1"
            if key in ("INP", "OUT"):
                continue
            elif key[:3] in ("SAV", "CAV"):
                pass
            elif key[:2] in ("SA", "CA"):
                continue

            if key == "EMB" or key[:2] in ("CK", "CV"):
                x = v[0]
            else:
                x = v[0][batch, positions][:, None]
            rms = (x.norm(dim=-1) / x.shape[-1] ** 0.5).mean(1)
            rms_per_key.setdefault(key, []).append(rms.float().cpu())

        for key in hdonut.cache:
            hdonut.cache[key] = []

    mags = {key: torch.log1p(torch.cat(rms).mean()).item() for key, rms in rms_per_key.items()}

    max_v = max(mags.values())
    colors = {
        (-1 if k == "EMB" else 0, k): colorsys.hsv_to_rgb(0.8, m / max_v, 1 - 0.4 * m / max_v) for k, m in mags.items()
    }
    for l in range(4):
        colors[(0, f"SA{l}")] = (0.2, 0.2, 0.2)
        colors[(0, f"CA{l}")] = (0.2, 0.2, 0.2)

    draw_donut(
        drawer,
        ["Question"],
        "Answer",
        colors,
        theme=theme,
        legends=False,
        frame_alpha=0.05,
    )

    cmap = lambda t: colorsys.hsv_to_rgb(0.8, t, 1 - 0.4 * t)
    draw_hbar(
        drawer,
        ((drawer.width - bar_w) / 2, bar_y, bar_w, bar_h),
        cmap,
        0,
        max_v,
        "log(1 + RMS)",
        fmt="{:.1f}",
    )
    drawer.save("./outputs/donut_mag.pdf")


if __name__ == "__main__":
    tyro.cli(main)
