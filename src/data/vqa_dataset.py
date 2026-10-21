from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from datasets import Dataset as HFDataset
from datasets import load_dataset
from PIL.Image import Image
from torch.utils.data import Dataset


@dataclass
class VQASample:
    uid: str
    image: Image
    question: str
    answers: list[str]
    meta: dict[str, Any] = field(default_factory=dict)


class VQADataset(Dataset[VQASample], ABC):
    def __init__(
        self,
        dataset_name: str,
        dataset_split: str,
        data_name: str,
        metric: str,
        shuffle: bool = False,
        fraction: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()

        self.dataset_name = dataset_name
        self.dataset_split = dataset_split
        self.data_name = data_name
        self.metric = metric

        ds = load_dataset(
            dataset_name,
            split=dataset_split,
        )
        if not isinstance(ds, HFDataset):
            raise TypeError(f"expected a Dataset, got {type(ds).__name__}")
        ds = self.prepare(ds)
        if shuffle:
            ds = ds.shuffle(seed=seed)
        if fraction < 1:
            ds = ds.select(range(round(fraction * len(ds))))
        self.ds = ds

    def prepare(self, ds: HFDataset) -> HFDataset:
        return ds

    def __len__(self) -> int:
        return len(self.ds)

    @abstractmethod
    def __getitem__(self, index: int) -> VQASample: ...

    @property
    def dataset_id(self) -> str:
        return self.data_name


def vqa_collate(samples: list[VQASample]) -> list[VQASample]:
    return samples


class DocVQA(VQADataset):
    def __getitem__(self, index: int) -> VQASample:
        ex = self.ds[index]
        image = ex["image"].convert("RGB")
        return VQASample(
            uid=str(ex["questionId"]),
            image=image,
            question=ex["question"],
            answers=ex["answers"],
            meta={
                "image_size": image.size,
                "qtype": ex["question_types"],
                "doc_id": ex["docId"],
                "page_no": ex["ucsf_document_page_no"],
            },
        )


class InfographicVQA(VQADataset):
    def __getitem__(self, index: int) -> VQASample:
        ex = self.ds[index]
        image = ex["image"].convert("RGB")
        return VQASample(
            uid=str(ex["questionId"]),
            image=image,
            question=ex["question"],
            answers=ex["answers"],
            meta={
                "image_size": image.size,
                "answer_type": ex["answer_type"],
                "reasoning": ex["operation/reasoning"],
                "ocr": ex["ocr"],
            },
        )


class ChartQA(VQADataset):
    def prepare(self, ds: HFDataset) -> HFDataset:
        return ds.map(lambda ex, i: {"uid": f"chartqa-{i}"}, with_indices=True)

    def __getitem__(self, index: int) -> VQASample:
        ex = self.ds[index]
        image = ex["image"].convert("RGB")
        return VQASample(
            uid=ex["uid"],
            image=image,
            question=ex["question"],
            answers=[ex["answer"]],
            meta={
                "image_size": image.size,
                "qtype": ex["type"],
            },
        )
