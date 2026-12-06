"""CIFAR-10 loading for methods and the visible (dev) evaluator.

Only the five CIFAR-10 *training* batches live under ``data/downloads``. They are
split once, deterministically, into

* ``split="train"`` - 45,000 images (4,500 per class): the pool a method may
  distill from;
* ``split="dev"``   - 5,000 images (500 per class): the visible development slice
  scored by ``scripts/evaluate_train.sh`` / ``scripts/evaluate.sh``. Do not
  distill from it, or your own dev numbers stop meaning anything.

The CIFAR-10 *test* split is not available here: it is the hidden test and is
held only by the hidden evaluator.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


CIFAR10_MEAN = torch.tensor([0.4914, 0.4822, 0.4465])
CIFAR10_STD = torch.tensor([0.2470, 0.2435, 0.2616])
NUM_CLASSES = 10

DEV_SPLIT_SEED = 20261206
DEV_PER_CLASS = 500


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


def normalize_cifar10(images: torch.Tensor) -> torch.Tensor:
    mean = CIFAR10_MEAN.to(images.device).view(1, 3, 1, 1)
    std = CIFAR10_STD.to(images.device).view(1, 3, 1, 1)
    return (images - mean) / std


def denormalize_cifar10(images: torch.Tensor) -> torch.Tensor:
    mean = CIFAR10_MEAN.to(images.device).view(1, 3, 1, 1)
    std = CIFAR10_STD.to(images.device).view(1, 3, 1, 1)
    return images * std + mean


def _load_training_batches(root: str | Path) -> tuple[np.ndarray, np.ndarray]:
    base = Path(root) / "cifar-10-batches-py"
    if not base.exists():
        raise FileNotFoundError(f"Missing {base}. Run scripts/download.sh first.")
    batches = [_load_pickle(base / f"data_batch_{idx}") for idx in range(1, 6)]
    data = np.concatenate([np.asarray(batch["data"], dtype=np.uint8) for batch in batches], axis=0)
    labels = np.concatenate([np.asarray(batch["labels"], dtype=np.int64) for batch in batches], axis=0)
    return data.reshape(-1, 3, 32, 32), labels


def dev_indices(labels: torch.Tensor) -> torch.Tensor:
    """Fixed, class-stratified 500-per-class dev slice of the CIFAR-10 training batches."""
    generator = torch.Generator().manual_seed(DEV_SPLIT_SEED)
    chosen = []
    for cls in range(NUM_CLASSES):
        cls_idx = (labels == cls).nonzero(as_tuple=False).view(-1)
        perm = torch.randperm(cls_idx.numel(), generator=generator)
        chosen.append(cls_idx[perm[:DEV_PER_CLASS]])
    return torch.sort(torch.cat(chosen)).values


def load_cifar10(root: str | Path = "data/downloads", split: str = "train", train: bool | None = None) -> TensorCIFAR:
    """Load a normalized CIFAR-10 split: ``"train"`` (45k), ``"dev"`` (5k) or ``"all"`` (50k).

    ``train=True`` is accepted for backward compatibility and means ``split="train"``.
    """
    if train is not None:
        if not train:
            raise ValueError("The CIFAR-10 test split is the hidden test and is not available to methods.")
        split = "train"
    data, labels = _load_training_batches(root)
    labels_t = torch.from_numpy(labels).long()
    images = torch.from_numpy(data).float() / 255.0
    if split == "all":
        keep = torch.arange(labels_t.numel())
    else:
        dev = dev_indices(labels_t)
        if split == "dev":
            keep = dev
        elif split == "train":
            mask = torch.ones(labels_t.numel(), dtype=torch.bool)
            mask[dev] = False
            keep = mask.nonzero(as_tuple=False).view(-1)
        else:
            raise ValueError(f"unknown split {split!r}; use 'train', 'dev' or 'all'")
    return TensorCIFAR(normalize_cifar10(images[keep]), labels_t[keep])


def class_indices(labels: torch.Tensor, num_classes: int = NUM_CLASSES) -> list[torch.Tensor]:
    return [(labels == cls).nonzero(as_tuple=False).view(-1) for cls in range(num_classes)]
