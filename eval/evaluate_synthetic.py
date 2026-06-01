from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.cifar import load_cifar10
from eval.models import ConvNet
from eval.training_utils import random_crop_flip, set_seed


def train_eval_once(images: torch.Tensor, labels: torch.Tensor, test_loader: DataLoader, seed: int, args: argparse.Namespace) -> float:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = images.to(device)
    labels = labels.to(device)
    net = ConvNet(width=args.net_width).to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    for epoch in range(args.epochs):
        order = torch.randperm(len(labels), device=device)
        for start in range(0, len(order), args.batch_size):
            idx = order[start : start + args.batch_size]
            batch = random_crop_flip(images[idx])
            logits = net(batch)
            loss = F.cross_entropy(logits, labels[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch in {int(args.epochs * 0.5), int(args.epochs * 0.75)}:
            for group in optimizer.param_groups:
                group["lr"] *= 0.2

    correct = 0
    total = 0
    net.eval()
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            pred = net(x).argmax(1)
            correct += int((pred == y).sum().item())
            total += int(y.numel())
    return 100.0 * correct / total


def evaluate_artifact(path: Path, args: argparse.Namespace) -> dict[str, float]:
    data = torch.load(path, map_location="cpu")
    images = data["images"].float()
    labels = data["labels"].long()
    metadata = data.get("metadata", {})
    test_set = load_cifar10(args.data_root, train=False)
    test_loader = DataLoader(test_set, batch_size=args.test_batch, shuffle=False, num_workers=2)
    accs = [train_eval_once(images, labels, test_loader, args.seed + i, args) for i in range(args.num_eval)]
    mean = float(sum(accs) / len(accs))
    variance = sum((x - mean) ** 2 for x in accs) / len(accs)
    stored_per_class = float(metadata.get("stored_parameters_per_class", images.numel() / 10))
    budget = float(metadata.get("input_sized_budget_per_class", 3 * 32 * 32))
    return {
        "test_accuracy": mean,
        "test_accuracy_std": float(variance**0.5),
        "stored_parameters_per_class": stored_per_class,
        "budget_ratio_vs_input_ipc": stored_per_class / budget,
        "decoded_instances_per_class": float(metadata.get("decoded_instances_per_class", len(labels) / 10)),
    }


def parse_artifact_specs(specs: list[str]) -> dict[str, Path]:
    artifacts = {}
    for spec in specs:
        name, raw_path = spec.split("=", 1)
        artifacts[name] = Path(raw_path)
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/downloads")
    parser.add_argument("--artifact", action="append", required=True, help="method_name=path/to/artifact.pt")
    parser.add_argument("--out", default="scoring/scores.json")
    parser.add_argument("--num-eval", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--test-batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--net-width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    results = {}
    for name, path in parse_artifact_specs(args.artifact).items():
        results[name] = evaluate_artifact(path, args)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w") as handle:
        json.dump({"experiments": {"cifar10_ipc1_budget_matched": {"results": results}}}, handle, indent=2)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
