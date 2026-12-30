import logging
from pathlib import Path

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


def get_visual_logitlens(hdonut: HyperDonut):
    decoder = hdonut.model.model.decoder
    last_layer = decoder.model.decoder.layers[-1]
    return nn.Sequential(
        last_layer.encoder_attn.v_proj,
        last_layer.encoder_attn.out_proj,
        decoder.model.decoder.layer_norm,
        decoder.lm_head,
    )


def is_ascii(s):
    return all(ord(c) < 128 for c in s)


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
    result: Tensor,
    output: Path,
):
    H, W = 80, 60
    entropy = torch.distributions.Categorical(logits=result).entropy().reshape(H, W).cpu()
    # max_prob = torch.max(result.softmax(-1), dim=-1).values.reshape(H, W).cpu()
    decoded = hdonut.model.processor.batch_decode(torch.argmax(result, dim=-1).unsqueeze(-1))
    # log.info("decoded: %s", decoded)

    drawer = Drawer(1920 * 2, 2560, dpi=300)
    image = model_view(hdonut, image)
    draw_image(drawer, (0, 0, 1920, 2560), image)
    draw_image(drawer, (1920, 0, 1920, 2560), image)
    draw_overlay(
        drawer,
        (1920, 0, 1920, 2560),
        texts={
            (i, j): decoded[i * W + j]
            for i in range(H)
            for j in range(W)
            if is_ascii(decoded[i * W + j]) and 1 / (1 + entropy[i, j].item()) > 0.5
        },
        patches={
            (i, j): (
                0.1,
                0.2,
                0.3,
                1 / (1 + entropy[i, j].item()) * 0.7,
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

    v_logitlens = get_visual_logitlens(hdonut)

    for batch in batched_samples:
        hdonut.clear()
        hdonut.set_hooks(["EMB"])
        hdonut.model.forward_prompt(batch, "first")
        emb = hdonut.cache["EMB"][0]
        with torch.no_grad():
            res = v_logitlens(emb)

        for b in range(len(batch)):
            display_example(
                hdonut,
                batch[b].image,
                res[b],
                Path(f"./outputs/overlayed_{b}.pdf"),
            )
        return


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    tyro.cli(main)
