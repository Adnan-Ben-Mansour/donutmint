import logging

import torch
import tyro
from torch import nn

from src.interp.hyperdonut import HyperDonut
from src.models.donut import Donut
from src.utils.config import instantiate_config

log = logging.getLogger(__name__)


def get_logitlens(hdonut: HyperDonut):
    decoder = hdonut.model.model.decoder
    return nn.Sequential(decoder.model.decoder.layer_norm, decoder.lm_head)


def main(
    n: int = 32,
    batch_size: int = 4,
    data_cfg: str = "./config/data/docvqa_validation.yaml",
    key: str = "MO3",
):
    hdonut = HyperDonut(Donut())

    dataset = instantiate_config(data_cfg)
    idxs = list(range(0, len(dataset), len(dataset) // n))[:n]
    assert len(idxs) == n, f"error: size of idxs {len(idxs)} != n={n}"
    batched_samples = [[dataset[idx] for idx in idxs[i : i + batch_size]] for i in range(0, n, batch_size)]

    logitlens = get_logitlens(hdonut)
    for batch in batched_samples:
        hdonut.clear()
        log.info("generate: %s", hdonut.model.generate(batch))

    for batch in batched_samples:
        hdonut.clear()
        hdonut.set_hooks([key])
        _, _, positions = hdonut.model.forward_prompt(batch, "first")  # get first generated token of KEY
        x = hdonut.cache[key][0]
        x_last = x[torch.arange(len(batch), device=x.device), positions]  # at the last position
        with torch.no_grad():
            res = logitlens(x_last)

        log.info(
            "logit lens at %s: %s",
            key,
            hdonut.model.processor.batch_decode(torch.argmax(res, dim=-1).unsqueeze(1)),
        )
        log.info("?: %s", hdonut.model.processor.tokenizer.convert_ids_to_tokens(res.argmax(-1)))
        log.info("real answers: %s", [b.answers for b in batch])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    tyro.cli(main)
