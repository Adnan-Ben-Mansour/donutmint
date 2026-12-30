import logging
from pathlib import Path
from typing import override

import PIL.Image
import torch
import tyro
from PIL.Image import Image
from torch import Tensor, nn

from src.interp.hyperdonut import HyperDonut
from src.models.donut import Donut
from src.rendering.drawer import Drawer
from src.rendering.overlay import draw_image, draw_overlay
from src.utils.config import instantiate_config

log = logging.getLogger(__name__)


class KeepHeads(nn.Module):
    def __init__(
        self,
        heads: list[int],
        num_heads: int = 16,
    ):
        super().__init__()
        self.heads = heads
        self.num_heads = num_heads
        self.remove_heads = [i for i in range(self.num_heads) if i not in self.heads]

    @override
    def forward(self, x: Tensor) -> Tensor:
        x = x.unflatten(-1, (self.num_heads, -1))
        x[..., self.remove_heads, :] = 0
        return x.flatten(-2)


def cross_attn(
    cross_attn_maps: Tensor,
    heads: list[int],
):
    res = cross_attn_maps[:, heads].amax(dim=1)
    return res / torch.sum(res, dim=-1)[:, None]  # (4, 4800) / (4,)


def model_view(
    hdonut: HyperDonut,
    image: Image,
) -> Image:
    proc = hdonut.model.processor.image_processor
    px = proc(images=image.convert("RGB"), return_tensors="pt").pixel_values[0]
    mean = torch.tensor(proc.image_mean)[:, None, None]
    std = torch.tensor(proc.image_std)[:, None, None]
    arr = ((px * std + mean).clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
    return PIL.Image.fromarray(arr)


def display_example(
    hdonut: HyperDonut,
    image: Image,
    results: Tensor,
    output: Path,
):
    H, W = 80, 60

    drawer = Drawer(1920 * 4, 2560, dpi=300)
    image = model_view(hdonut, image)
    for ell in range(4):
        draw_image(drawer, (ell * 1920, 0, 1920, 2560), image)
        draw_overlay(
            drawer,
            (ell * 1920, 0, 1920, 2560),
            texts={},
            patches={
                (i, j): (
                    0.6,
                    0.1,
                    0.1,
                    (results[ell][i, j] * 100).clamp(max=1.0).item(),
                )
                for i in range(H)
                for j in range(W)
            },
        )
    drawer.save(output)


def main(
    n: int = 32,
    batch_size: int = 4,
    data_cfg: str = "./config/data/docvqa_validation.yaml",
):
    hdonut = HyperDonut(Donut())

    dataset = instantiate_config(data_cfg)
    idxs = list(range(0, len(dataset), len(dataset) // n))[:n]
    assert len(idxs) == n, f"error: size of idxs {len(idxs)} != n={n}"
    batched_samples = [[dataset[idx] for idx in idxs[i : i + batch_size]] for i in range(0, n, batch_size)]

    heads = list(range(16))

    for batch in batched_samples[1:]:
        log.info(batch)
        hdonut.clear()
        hdonut.set_hooks([f"CA{ell}" for ell in range(4)])
        _, _, pos = hdonut.model.forward_prompt(batch, "first")
        res = []
        with torch.no_grad():
            for ell in range(4):
                emb = hdonut.cache[f"CA{ell}"][0]
                idx = torch.arange(emb.shape[0], device=emb.device)
                res.append(cross_attn(emb[idx, :, pos], heads).reshape(-1, 80, 60))

        for b in range(len(batch)):
            display_example(
                hdonut,
                batch[b].image,
                results=torch.stack([r[b] for r in res], dim=0),
                output=Path(f"./outputs/ca_{b}.pdf"),
            )
        return


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    tyro.cli(main)
