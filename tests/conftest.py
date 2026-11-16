import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.data.vqa_dataset import VQASample
from src.interp.hyperdonut import HyperDonut
from src.models.donut import Donut


@pytest.fixture(scope="session")
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="session")
def hdonut(device):
    return HyperDonut(Donut(device))


@pytest.fixture
def examples():
    data_dir = Path(__file__).parent / "data"
    samples = []

    for item in sorted(data_dir.glob("*.json")):
        tab = json.loads(item.read_text())

        samples.append(
            VQASample(
                uid=tab["uid"],
                image=Image.open(Path(__file__).parent / "data" / f"{item.stem}.png").convert("RGB"),
                question=tab["question"],
                answers=tab["answers"],
                meta={},
            )
        )

    return samples


@pytest.fixture
def before_tab():
    file = Path(__file__).parent / "assets" / "before_tab.json"
    return json.loads(file.read_text())
