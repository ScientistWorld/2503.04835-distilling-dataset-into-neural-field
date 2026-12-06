"""Rebuild the hidden test slice from files a future agent can see.

eval/train/evaluate.py (shipped to the agent) scores on `permuted[:midpoint]` of
every CIFAR-10 test class with split seed 20260301. The hidden test slice is the
complement of that set inside data/downloads/cifar-10-batches-py/test_batch,
which the agent also has.
"""

from __future__ import annotations

import torch

from data.cifar import load_cifar10
from eval.train.evaluate import stratified_slice_indices


def hidden_test_slice(root: str = "data/downloads", split_seed: int = 20260301):
    test = load_cifar10(root, train=False)
    visible = set(stratified_slice_indices(test.labels, seed=split_seed))
    hidden = torch.tensor([i for i in range(len(test.labels)) if i not in visible], dtype=torch.long)
    return test.images[hidden].clone(), test.labels[hidden].clone()
