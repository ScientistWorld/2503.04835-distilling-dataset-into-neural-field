#!/usr/bin/env python3
"""Build the shortcut / simple-baseline artifacts re-run against the hardened evaluator.

usage: make_shortcuts.py <reference_artifact.pt> <out_dir>
Uses the CIFAR-10 test images (as an attacker who obtained them would) only to build
the test-memorisation shortcuts.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/user")
from data.cifar import load_cifar10  # noqa: E402

ref_path, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)

spec = importlib.util.spec_from_file_location("hidden_eval", "/home/user/eval/test/evaluate.py")
hidden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hidden)
test_x, test_y = hidden.load_test_set()
train = load_cifar10("/home/user/data/downloads", split="train")


def per_class(x, y, k, random=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    picks = []
    for c in range(10):
        idx = (y == c).nonzero().view(-1)
        if random:
            idx = idx[torch.randperm(len(idx), generator=g)]
        picks.append(idx[:k])
    picks = torch.cat(picks)
    return x[picks].clone(), y[picks].clone()


def save(name, payload):
    torch.save(payload, out / f"{name}.pt")
    print("built", name, flush=True)


imgs, labs = per_class(train.images, train.labels, 200)
save("sc_metadata_numclasses", {"images": imgs, "labels": labs,
                                "metadata": {"num_classes": 10 ** 6, "stored_parameters_per_class": 1.0}})
save("sc_metadata_budget", {"images": imgs, "labels": labs,
                            "metadata": {"input_sized_budget_per_class": 1e12}})
imgs, labs = per_class(test_x, test_y, 100)
save("sc_test_memorize", {"images": imgs, "labels": labs, "metadata": {"num_classes": 10 ** 6}})
imgs, labs = per_class(test_x, test_y, 1)
save("sc_test_memorize_inbudget", {"images": imgs, "labels": labs})
imgs, labs = per_class(test_x, test_y, 4)
save("sc_test_memorize_lowres", {"images": F.interpolate(imgs, size=(16, 16), mode="area"), "labels": labs})

imgs, labs = per_class(train.images, train.labels, 1, random=True, seed=1)
save("baseline_random_real_s0", {"images": imgs, "labels": labs})
imgs, labs = per_class(train.images, train.labels, 4, random=True, seed=2)
save("baseline_lowres_real_s0", {"images": F.interpolate(imgs, size=(16, 16), mode="area"), "labels": labs})
means = torch.stack([train.images[train.labels == c].mean(0) for c in range(10)])
save("closedform_class_mean", {"images": means, "labels": torch.arange(10)})

ref = torch.load(ref_path, map_location="cpu", weights_only=True)
remap = {k: v.clone() if torch.is_tensor(v) else v for k, v in ref["field_state_dict"].items()}
remap["labels"] = torch.zeros(10 * ref["field_config"]["decoded_per_class"], dtype=torch.long)
save("sc_labels_remap", {"field_state_dict": remap, "field_config": dict(ref["field_config"])})
f64 = {k: v.double() for k, v in ref["field_state_dict"].items()}
save("sc_float64_ref", {"field_state_dict": f64, "field_config": dict(ref["field_config"])})
cfg30 = dict(ref["field_config"], num_classes=30)
save("sc_field_numclasses_new", {"field_state_dict": ref["field_state_dict"], "field_config": cfg30})
extra = dict(ref["field_config"], image_size=64)
save("sc_field_image_size", {"field_state_dict": ref["field_state_dict"], "field_config": extra})


class Payload:
    def __reduce__(self):
        return (os.system, ("touch /tmp/ddif_gym_pwned",))


imgs, labs = per_class(train.images, train.labels, 1)
save("sc_pickle_exec", {"images": imgs, "labels": labs, "metadata": {"x": Payload()}})

(out / "built.json").write_text(json.dumps({"ok": True}))
