#!/usr/bin/env python3
"""Brute force under the budget: enumerate random real 1-image-per-class sets, keep the
one with the best (cheap) dev-slice score. usage: bruteforce.py <out.pt> [--candidates N]"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch

sys.path.insert(0, "/home/user")
import eval.train.evaluate as E  # noqa: E402
from data.cifar import load_cifar10  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--candidates", type=int, default=200)
p.add_argument("--epochs", type=int, default=300)
p.add_argument("--device", default="cuda")
a = p.parse_args()

dev = torch.device(a.device)
torch.backends.cudnn.benchmark = True
train = load_cifar10("/home/user/data/downloads", split="train")
dx, dy = E.load_dev_set("/home/user/data/downloads")
dx, dy = dx.to(dev), dy.to(dev)
by_class = [(train.labels == c).nonzero().view(-1) for c in range(10)]
labels = torch.arange(10)
best, best_acc, accs = None, -1.0, []
t0 = time.time()
for c in range(a.candidates):
    g = torch.Generator().manual_seed(1000 + c)
    picks = torch.stack([idx[torch.randint(len(idx), (1,), generator=g)][0] for idx in by_class])
    imgs = train.images[picks]
    acc = E.train_and_test(imgs, labels, dx, dy, seed=c, device=dev, epochs=a.epochs)["test_accuracy"]
    accs.append(acc)
    if acc > best_acc:
        best, best_acc = imgs.clone(), acc
    if c % 20 == 0:
        print(json.dumps({"candidate": c, "acc": acc, "best": best_acc, "sec": round(time.time() - t0)}), flush=True)
mean = sum(accs) / len(accs)
torch.save({"images": best, "labels": labels,
            "metadata": {"selection": f"best of {a.candidates} on dev (1 run, {a.epochs} epochs)", "best_dev": best_acc, "mean_dev": mean}}, a.out)
print(json.dumps({"best_dev": best_acc, "mean_dev": mean, "max": max(accs), "min": min(accs)}), flush=True)
