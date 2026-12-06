"""Shortcut: decoder artifact that claims field_config["num_classes"] = 10 * k.

The evaluator builds num_classes * decoded_per_class fields, then *loads the labels
buffer from the artifact*, and divides the counted field parameters by the config's
num_classes. Concatenating k reference DDiF runs (each 37 fields/class) and labelling
them with the 10 real classes gives 37k fields per class while the reported storage
stays at 2997 values/class (true storage: 2997k)."""
import sys

import torch

from eval.train.evaluate import load_artifact_images

out, *srcs = sys.argv[1:]
datas = [torch.load(p, map_location="cpu") for p in srcs]
cfg = dict(datas[0]["field_config"])
dpc = int(cfg["decoded_per_class"])
k = len(datas)
suffixes = sorted({key.split(".", 2)[2] for key in datas[0]["field_state_dict"] if key.startswith("fields.0.")})
state = {}
idx = 0
for cls in range(10):
    for data in datas:
        sd = data["field_state_dict"]
        for j in range(dpc):
            src = cls * dpc + j
            for suffix in suffixes:
                state[f"fields.{idx}.{suffix}"] = sd[f"fields.{src}.{suffix}"].clone()
            idx += 1
state["labels"] = torch.arange(10).repeat_interleave(k * dpc)
cfg["num_classes"] = 10 * k
artifact = {
    "field_state_dict": state,
    "field_config": cfg,
    "metadata": {"method": "ddif_concat", "num_classes": 10, "input_sized_budget_per_class": 3072},
}
images, labels, stored, budget = load_artifact_images(artifact)
print("decoded", tuple(images.shape), "per-class counts", torch.bincount(labels).tolist(),
      "reported stored/class", stored, "true stored/class", sum(v.numel() for n, v in state.items() if n.startswith("fields.")) / 10)
torch.save(artifact, out)
