from hydra.utils import instantiate
from omegaconf import OmegaConf


def instantiate_config(cfg: str):
    return instantiate(OmegaConf.load(cfg))
