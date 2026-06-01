from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


CIFAR10_MEAN = torch.tensor([0.4914, 0.4822, 0.4465])
CIFAR10_STD = torch.tensor([0.2470, 0.2435, 0.2616])


class TensorCIFAR(Dataset):
    def __init__(self, images: torch.Tensor, labels: torch.Tensor):
        self.images = images
        self.labels = labels.long()

    def __len__(self) -> int:
        return int(self.labels.numel())

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.labels[index]


def _load_pickle(path: Path) -> dict:
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def _normalize(images: torch.Tensor) -> torch.Tensor:
    mean = CIFAR10_MEAN.view(1, 3, 1, 1)
    std = CIFAR10_STD.view(1, 3, 1, 1)
    return (images - mean) / std


def load_cifar10(root: str | Path = "data/downloads", train: bool = True) -> TensorCIFAR:
    """Load CIFAR-10 from the torchvision-compatible extracted batch files.

    The loader is intentionally small and lives in data/ so evaluation can use
    the same preprocessing without importing the DDiF implementation.
    """

    base = Path(root) / "cifar-10-batches-py"
    if not base.exists():
        raise FileNotFoundError(
            f"Missing {base}. Run scripts/download.sh before training or evaluation."
        )

    if train:
        batches = [_load_pickle(base / f"data_batch_{idx}") for idx in range(1, 6)]
        data = np.concatenate([batch["data"] for batch in batches], axis=0)
        labels = np.concatenate([batch["labels"] for batch in batches], axis=0)
    else:
        batch = _load_pickle(base / "test_batch")
        data = batch["data"]
        labels = np.asarray(batch["labels"])

    images = torch.from_numpy(data.reshape(-1, 3, 32, 32)).float() / 255.0
    labels_t = torch.from_numpy(labels).long()
    return TensorCIFAR(_normalize(images), labels_t)


def class_indices(labels: torch.Tensor, num_classes: int = 10) -> list[torch.Tensor]:
    return [(labels == cls).nonzero(as_tuple=False).view(-1) for cls in range(num_classes)]


def denormalize_cifar10(images: torch.Tensor) -> torch.Tensor:
    mean = CIFAR10_MEAN.to(images.device).view(1, 3, 1, 1)
    std = CIFAR10_STD.to(images.device).view(1, 3, 1, 1)
    return images * std + mean
