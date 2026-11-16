import json
import logging
import os

import torch
import tyro
from tqdm import tqdm
from tqdm.contrib.itertools import product

from src.data.vqa_dataset import VQASample
from src.interp.hyperdonut import HyperDonut
from src.models.donut import Donut
from src.utils.config import instantiate_config

log = logging.getLogger(__name__)


def before(
    hdonut: HyperDonut,
    samples: list[VQASample],
    k1: str,
    k2: str,
) -> bool:
    """Test if key1 alters key2"""
    hdonut.clear()
    hdonut.set_hooks([k1, k2])
    hdonut.model.forward_prompt(samples, "first")
    activations = hdonut.cache[k1]
    clear = hdonut.cache[k2]

    hdonut.clear()
    hdonut.set_hooks([k1, k2])
    hdonut.overwrite[k1] = [torch.zeros_like(a) for a in activations]
    hdonut.model.forward_prompt(samples, "first")
    edited = hdonut.cache[k2]

    return not torch.allclose(clear[0], edited[0])


def compute_before_tab(
    hdonut: HyperDonut,
    samples: list[VQASample],
) -> dict[str, dict[str, bool]]:
    all_modules = HyperDonut.all_modules

    hdonut.clear()
    hdonut.set_hooks(all_modules)
    hdonut.model.forward_prompt(samples, "first")
    clean = {k: [t.clone() for t in hdonut.cache[k]] for k in all_modules}

    tab = {k: {} for k in all_modules}
    for k1 in tqdm(all_modules, desc="ablations"):
        hdonut.clear()
        hdonut.set_hooks(all_modules)
        hdonut.overwrite[k1] = [torch.zeros_like(a) for a in clean[k1]]
        hdonut.model.forward_prompt(samples, "first")
        for k2 in all_modules:
            tab[k1][k2] = not torch.allclose(clean[k2][0], hdonut.cache[k2][0])
    return tab


def main(
    data_cfg: str = "./config/data/docvqa_validation.yaml",
    before_path: str = "./outputs/before_tab.json",
):
    dataset = instantiate_config(data_cfg)
    device = "cuda"
    hdonut = HyperDonut(Donut(device))
    samples = [dataset[0]]

    if not os.path.exists(before_path):
        before_tab = compute_before_tab(hdonut, samples)
        with open(before_path, "w") as file:
            json.dump(before_tab, file, indent=4)
    else:
        with open(before_path, "r") as file:
            before_tab = json.load(file)

    for k1, k2 in product(HyperDonut.all_modules, repeat=2):
        hdonut_before = hdonut.before(k1, k2)
        tab_before = before_tab[k1][k2]
        if hdonut_before != tab_before:
            log.error(f"hdonut.before({k1}, {k2}) = {hdonut_before} != {tab_before} ")


if __name__ == "__main__":
    tyro.cli(main)
