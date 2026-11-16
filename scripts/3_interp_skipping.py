import colorsys

import matplotlib
import tol_colors as tc
import torch
import tyro
from torch import Tensor
from tqdm import tqdm

from src.data.vqa_dataset import VQASample
from src.interp.hyperdonut import HyperDonut
from src.models.donut import Donut
from src.rendering.drawer import Drawer
from src.rendering.primitives import draw_hbar
from src.rendering.teacher import draw_donut
from src.utils.config import instantiate_config


def skipping(
    hdonut: HyperDonut,
    samples: list[VQASample],
    src: str,
    dest: str,
) -> Tensor:
    """Mean L2 distance between next-token distributions, with and without the part between src and dest."""
    assert hdonut.before(src, dest), f"{dest} must depend on {src}"
    assert hdonut.before(dest, "OUT"), f"{dest} must impact OUT"
    batch = torch.arange(len(samples))

    hdonut.clear()
    hdonut.set_hooks([src, "OUT"])
    _, _, positions = hdonut.model.forward_prompt(samples, "first")
    activations = [a.clone() for a in hdonut.cache[src]]
    initial = hdonut.cache["OUT"][0][batch, positions].float().softmax(-1)

    hdonut.clear()
    hdonut.set_hooks([dest, "OUT"])
    hdonut.overwrite[dest] = activations
    hdonut.model.forward_prompt(samples, "first")
    edited = hdonut.cache["OUT"][0][batch, positions].float().softmax(-1)

    return (edited - initial).norm(dim=-1).mean()


def batched_skipping(
    hdonut: HyperDonut,
    batched_samples: list[list[VQASample]],
    src: str,
    dest: str,
) -> Tensor:
    values = [len(samples) * skipping(hdonut, samples, src, dest) for samples in batched_samples]
    weights = [len(samples) for samples in batched_samples]
    return torch.stack(values).sum() / sum(weights)


def main(
    n: int = 32,
    batch_size: int = 4,
    data_cfg: str = "./config/data/docvqa_validation.yaml",
    output: str = "./outputs/interp_skipping",
):
    dataset = instantiate_config(data_cfg)
    idxs = list(range(0, len(dataset), len(dataset) // n))[:n]
    assert len(idxs) == n, f"error: size of idxs {len(idxs)} != n={n}"

    hdonut = HyperDonut(Donut())
    batched_samples = [[dataset[idx] for idx in idxs[i : i + batch_size]] for i in range(0, n, batch_size)]

    blocks: list[tuple[str, str, list[str]]] = [
        ("SI0", "SO0", ["SI0", "SV0", "SK0", "SQ0", "SA0", "SAV0", "SO0"]),
        ("SI1", "SO1", ["SI1", "SV1", "SK1", "SQ1", "SA1", "SAV1", "SO1"]),
        ("SI2", "SO2", ["SI2", "SV2", "SK2", "SQ2", "SA2", "SAV2", "SO2"]),
        ("SI3", "SO3", ["SI3", "SV3", "SK3", "SQ3", "SA3", "SAV3", "SO3"]),
        ("CI0", "CO0", ["CI0", "CQ0", "CV0", "CK0", "CA0", "CAV0", "CO0"]),
        ("CI1", "CO1", ["CI1", "CQ1", "CV1", "CK1", "CA1", "CAV1", "CO1"]),
        ("CI2", "CO2", ["CI2", "CQ2", "CV2", "CK2", "CA2", "CAV2", "CO2"]),
        ("CI3", "CO3", ["CI3", "CQ3", "CV3", "CK3", "CA3", "CAV3", "CO3"]),
        ("MI0", "MO0", ["MI0", "MX0", "MO0"]),
        ("MI1", "MO1", ["MI1", "MX1", "MO1"]),
        ("MI2", "MO2", ["MI2", "MX2", "MO2"]),
        ("MI3", "MO3", ["MI3", "MX3", "MO3"]),
    ]

    cmap = tc.colormaps["YlOrBr"]

    res = {}
    colors = {}
    minmax = float("inf"), -float("inf")
    for block in tqdm(blocks):
        pp = batched_skipping(hdonut, batched_samples, block[0], block[1]).item()
        for k in block[2]:
            res[k] = pp
            minmax = min(minmax[0], pp), max(minmax[1], pp)

    for k, v in res.items():
        colors[(0, k)] = cmap((v - minmax[0]) / (minmax[1] - minmax[0]))

    CODES = ["SI", "SV", "SK", "SQ", "SA", "SAV", "SO", "CI", "CV", "CK", "CQ", "CA", "CAV", "CO", "MI", "MX", "MO"]

    kinds_hsv = {"S": (0.61, 0.25, 0.8), "C": (0.94, 0.25, 0.8), "M": (0.29, 0.25, 0.8)}
    hsv_theme = {
        (-1, "IMG"): (0.03, 0.7, 0.8),
        (-1, "EMB"): (0.03, 0.35, 0.8),
        (-1, "INP"): (0.6, 0.5, 0.5),
        (-1, "OUT"): (0.6, 0.5, 0.5),
    }
    hsv_theme |= {(-1, f"{c}{l}"): kinds_hsv[c[0]] for c in CODES for l in range(4)}
    theme = {k: colorsys.hsv_to_rgb(*v) for k, v in hsv_theme.items()}

    fontsize = 48
    text_h = 1.5 * fontsize
    bar_w, bar_h = 1400, 60
    bar_y = 700 + 640 * 1 + 110 + 40 + text_h
    height = bar_y + bar_h + text_h + 50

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
        minmax[0],
        minmax[1],
        r"Skipping ($\|p_\mathrm{skip} - p\|_2$)",
        fontsize=fontsize,
        fmt="{:.1f}",
    )
    drawer.save(f"{output}.pdf")


if __name__ == "__main__":
    tyro.cli(main)
