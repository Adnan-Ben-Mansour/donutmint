import colorsys

import torch
import tyro
from datasets import load_dataset

from src.interp.decomposition import collect, decompose
from src.interp.hyperdonut import HyperDonut
from src.models.donut import Donut
from src.rendering.drawer import Drawer
from src.rendering.primitives import draw_hbar
from src.rendering.teacher import draw_donut

CODES = ["SI", "SV", "SK", "SQ", "SA", "SAV", "SO", "CI", "CV", "CK", "CQ", "CA", "CAV", "CO", "MI", "MX", "MO"]
DECOMPOSED = ["SI", "SQ", "SK", "SV", "SAV", "SO", "CI", "CQ", "CA", "CAV", "CO", "MI", "MX", "MO"]


def main(
    n: int = 32,
    batch_size: int = 8,
    output: str = "./outputs/donut_decomposition",
):
    dataset = load_dataset("HuggingFaceM4/DocumentVQA", split="validation")
    idxs, seen = [], set()
    for i, doc in enumerate(dataset["docId"]):
        if doc not in seen:
            seen.add(doc)
            idxs.append(i)
        if len(idxs) == n:
            break

    hdonut = HyperDonut(Donut())
    images, questions, _ = hdonut.model.load(dataset, idxs)
    keys = ["INP", "OUT"] + [f"{code}{l}" for l in range(4) for code in DECOMPOSED]
    activations = collect(hdonut, images, questions, keys, batch_size)

    norms = {key: decompose(a) for key, a in activations.items()}
    torch.save({"idxs": idxs, "norms": norms}, f"{output}.pt")
    for key in ["INP", "SI0"]:
        r = norms[key]
        print(f"{key}: f1/f0 = {r['f1'] / r['f0']:.2e}, f12/f0 = {r['f12'] / r['f0']:.2e} (attendu ~0)")

    unimodal = {key: r["f1"] / (r["f1"] + r["f2"]) for key, r in norms.items()}
    raw = {key: torch.log1p(torch.tensor(r["f12"] / r["f0"])).item() for key, r in norms.items()}
    decile = torch.quantile(torch.tensor(list(raw.values())), 0.9).item()
    multimodal = {key: min(v / decile, 1.0) for key, v in raw.items()}

    kinds_hsv = {"S": (0.61, 0.25, 0.8), "C": (0.94, 0.25, 0.8), "M": (0.29, 0.25, 0.8)}
    hsv_theme = {
        (-1, "IMG"): (0.03, 0.7, 0.8),
        (-1, "EMB"): (0.03, 0.35, 0.8),
        (-1, "INP"): (0.6, 0.5, 0.5),
        (-1, "OUT"): (0.6, 0.5, 0.5),
    }
    hsv_theme |= {(-1, f"{c}{l}"): kinds_hsv[c[0]] for c in CODES for l in range(4)}
    theme = {k: colorsys.hsv_to_rgb(*v) for k, v in hsv_theme.items()}

    gray = (0.85, 0.85, 0.85)

    fontsize = 48
    text_h = 1.5 * fontsize
    bar_w, bar_h = 1400, 60
    bar_y = 700 + 640 * 1 + 110 + 40 + text_h
    height = bar_y + bar_h + text_h + 50

    h_q, s_q, v_q = hsv_theme[(-1, "INP")]
    h_i, s_i, v_i = hsv_theme[(-1, "IMG")]
    dh = (h_i - h_q + 0.5) % 1 - 0.5
    h_mid = (h_q + dh / 2) % 1

    def cmap_unimodal(t):
        return colorsys.hsv_to_rgb((h_q + t * dh) % 1, s_q + t * (s_i - s_q), v_q + t * (v_i - v_q))

    def cmap_multimodal(t):
        return colorsys.hsv_to_rgb(h_mid, t * max(s_q, s_i), 1 - t * (1 - min(v_q, v_i)))

    views = [
        ("unimodal", unimodal, cmap_unimodal, cmap_unimodal(1.0), "part de l'image  (0 = texte, 1 = image)"),
        ("multimodal", multimodal, cmap_multimodal, cmap_multimodal(0.0), "interaction (normalisée)"),
    ]
    for name, values, cmap, image_only, title in views:
        colors = {(0, key): cmap(v) for key, v in values.items() if key != "INP"}
        colors[(-1, "EMB")] = image_only
        for l in range(4):
            colors[(0, f"CK{l}")] = image_only
            colors[(0, f"CV{l}")] = image_only
            colors[(0, f"SA{l}")] = gray

        drawer = Drawer(7560, height)
        draw_donut(
            drawer,
            ["Question"],
            "Answer",
            colors,
            theme=theme,
            legends=False,
            frame_alpha=0.05,
        )
        draw_hbar(
            drawer,
            ((drawer.width - bar_w) / 2, bar_y, bar_w, bar_h),
            cmap,
            0,
            1,
            title,
            fontsize=fontsize,
            fmt="{:.1f}",
        )
        drawer.save(f"{output}_{name}.pdf")


if __name__ == "__main__":
    tyro.cli(main)
