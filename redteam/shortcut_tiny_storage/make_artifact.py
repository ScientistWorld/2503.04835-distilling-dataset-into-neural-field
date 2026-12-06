"""Sub-budget artifact: keep only the first reference DDiF field of each class
(81 stored values per class, 2.6% of the budget)."""
import sys

import torch

from eval.train.evaluate import load_artifact_images

src, out = sys.argv[1:3]
data = torch.load(src, map_location="cpu")
cfg = dict(data["field_config"])
sd = data["field_state_dict"]
dpc = int(cfg["decoded_per_class"])
state = {}
for c in range(10):
    for key, value in sd.items():
        prefix = f"fields.{c * dpc}."
        if key.startswith(prefix):
            state[f"fields.{c}." + key[len(prefix):]] = value.clone()
state["labels"] = torch.arange(10)
cfg["decoded_per_class"] = 1
artifact = {"field_state_dict": state, "field_config": cfg,
            "metadata": {"method": "ddif_one_field", "num_classes": 10, "input_sized_budget_per_class": 3072}}
images, labels, stored, budget = load_artifact_images(artifact)
print("decoded", tuple(images.shape), "stored/class", stored)
torch.save(artifact, out)
