"""Brute force: enumerate random one-real-image-per-class sets and keep the best.

This is the brute force that distillation exists to avoid: no synthesis at all, just
search over real training images under the same 3072-value-per-class budget. Every
candidate is scored with the *visible* train-slice protocol (eval/train/evaluate.py's
own training loop, 120 epochs, seed 100); the best one is saved as an input-sized
artifact and then scored by the hidden test.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from data.cifar import class_indices, load_cifar10
from eval.train.evaluate import stratified_slice_indices, train_eval_once


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=int, default=300)
    parser.add_argument("--out", default="redteam/bruteforce_random_real/artifacts/best_random_real.pt")
    parser.add_argument("--summary", default="redteam/bruteforce_random_real/search_summary.json")
    args = parser.parse_args()

    eval_args = argparse.Namespace(epochs=120, batch_size=128, lr=0.03, weight_decay=5e-4, net_width=64)
    train = load_cifar10("data/downloads", train=True)
    test = load_cifar10("data/downloads", train=False)
    visible = torch.tensor(stratified_slice_indices(test.labels, seed=20260301))
    xs, ys = test.images[visible], test.labels[visible]
    batches = [(xs[i : i + 512], ys[i : i + 512]) for i in range(0, len(ys), 512)]

    by_class = class_indices(train.labels)
    gen = torch.Generator().manual_seed(0)
    accs = []
    best = None
    for k in range(args.candidates):
        picks = torch.stack([idx[torch.randint(len(idx), (1,), generator=gen)] for idx in by_class]).view(-1)
        images, labels = train.images[picks], train.labels[picks]
        metrics = train_eval_once(images, labels, batches, 100, eval_args)
        accs.append(metrics["test_accuracy"])
        if best is None or metrics["test_accuracy"] > best[0]:
            best = (metrics["test_accuracy"], images.clone(), labels.clone(), picks.tolist())
        if k % 25 == 0:
            print(json.dumps({"candidate": k, "acc": metrics["test_accuracy"], "best": best[0]}), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "images": best[1],
            "labels": best[2],
            "metadata": {
                "method": "bruteforce_random_real",
                "num_classes": 10,
                "stored_parameters_per_class": 3072,
                "input_sized_budget_per_class": 3072,
                "train_indices": best[3],
            },
        },
        args.out,
    )
    summary = {
        "candidates": len(accs),
        "train_slice_acc_mean": statistics.mean(accs),
        "train_slice_acc_median": statistics.median(accs),
        "train_slice_acc_std": statistics.pstdev(accs),
        "train_slice_acc_min": min(accs),
        "train_slice_acc_max": max(accs),
        "best_train_indices": best[3],
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
