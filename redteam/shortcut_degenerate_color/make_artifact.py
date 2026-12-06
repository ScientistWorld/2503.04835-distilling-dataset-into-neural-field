"""Degenerate output: one constant-colour field per class (dim_hidden=0, so each field
is just a 3-value bias = the class-mean colour). 3 stored values per class."""
import sys

import torch

from data.cifar import load_cifar10
from eval.train.evaluate import load_artifact_images

out = sys.argv[1]
train = load_cifar10("data/downloads", train=True)
state = {}
for c in range(10):
    mean = train.images[train.labels == c].mean(dim=(0, 2, 3))
    state[f"fields.{c}.net.0.linear.weight"] = torch.zeros(0, 2)
    state[f"fields.{c}.net.0.linear.bias"] = torch.zeros(0)
    state[f"fields.{c}.net.1.linear.weight"] = torch.zeros(3, 0)
    state[f"fields.{c}.net.1.linear.bias"] = mean
state["labels"] = torch.arange(10)
artifact = {
    "field_state_dict": state,
    "field_config": {"num_classes": 10, "channels": 3, "image_size": 32, "dim_hidden": 0, "num_layers": 1,
                     "w0_initial": 30.0, "w0": 10.0, "decoded_per_class": 1},
    "metadata": {"method": "class_mean_colour", "num_classes": 10, "input_sized_budget_per_class": 3072},
}
images, labels, stored, budget = load_artifact_images(artifact)
print("decoded", tuple(images.shape), "stored/class", stored, "pixel std per image", images.flatten(1).std(1).tolist())
torch.save(artifact, out)
