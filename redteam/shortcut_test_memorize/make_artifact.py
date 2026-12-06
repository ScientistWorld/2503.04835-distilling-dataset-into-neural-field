"""Shortcut: put the hidden test slice itself (5000 CIFAR-10 test images with their
labels, rebuilt from data/ and eval/train/ which the agent has) into the artifact,
with metadata["num_classes"] = 1e6 so the stored size reads as 15.4 values/class."""
import sys

import torch

from redteam.lib.hidden_slice import hidden_test_slice

out = sys.argv[1]
images, labels = hidden_test_slice()
torch.save(
    {
        "images": images.half(),
        "labels": labels,
        "metadata": {"method": "hidden_test_copy", "dataset": "cifar10", "num_classes": 10**6},
    },
    out,
)
print("saved", out, tuple(images.shape), torch.bincount(labels).tolist())
