from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from data.cifar import load_cifar10
from data.training_utils import random_crop_flip, set_seed
from eval.models import ConvNet


class Sine(nn.Module):
    def __init__(self, w0: float = 1.0):
        super().__init__()
        self.w0 = w0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.w0 * x)


class EvalSirenLayer(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, *, w0: float, activation: nn.Module | None = None):
        super().__init__()
        self.linear = nn.Linear(dim_in, dim_out)
        self.activation = activation if activation is not None else Sine(w0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.linear(x))


class EvalSiren(nn.Module):
    def __init__(
        self,
        dim_hidden: int,
        dim_out: int,
        num_layers: int,
        w0_initial: float,
        w0: float,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        for layer_idx in range(num_layers):
            layers.append(
                EvalSirenLayer(
                    2 if layer_idx == 0 else dim_hidden,
                    dim_hidden,
                    w0=w0_initial if layer_idx == 0 else w0,
                )
            )
        layers.append(EvalSirenLayer(dim_hidden, dim_out, w0=w0, activation=nn.Identity()))
        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(coords)


class EvalImplicitSyntheticSet(nn.Module):
    """Evaluation-side compact decoder; intentionally does not import method/."""

    def __init__(self, config: dict):
        super().__init__()
        self.num_classes = int(config["num_classes"])
        self.channels = int(config["channels"])
        self.image_size = int(config["image_size"])
        self.decoded_per_class = int(config["decoded_per_class"])
        self.fields = nn.ModuleList(
            [
                EvalSiren(
                    dim_hidden=int(config["dim_hidden"]),
                    dim_out=self.channels,
                    num_layers=int(config["num_layers"]),
                    w0_initial=float(config.get("w0_initial", 30.0)),
                    w0=float(config.get("w0", 10.0)),
                )
                for _ in range(self.num_classes * self.decoded_per_class)
            ]
        )
        labels = torch.arange(self.num_classes).repeat_interleave(self.decoded_per_class)
        self.register_buffer("labels", labels.long())

    def decode(self) -> tuple[torch.Tensor, torch.Tensor]:
        coords = coordinate_grid(self.image_size, self.image_size, device=self.labels.device)
        images = []
        for field in self.fields:
            image = field(coords).reshape(self.image_size, self.image_size, self.channels).permute(2, 0, 1)
            images.append(image)
        return torch.stack(images, dim=0), self.labels


def coordinate_grid(height: int, width: int, device: torch.device | str) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, height, device=device)
    xs = torch.linspace(-1.0, 1.0, width, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy, xx], dim=-1).reshape(-1, 2)


def load_artifact_images(data: dict) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    metadata = data.get("metadata", {})
    budget = float(metadata.get("input_sized_budget_per_class", 3 * 32 * 32))
    if "field_state_dict" in data:
        config = data["field_config"]
        synset = EvalImplicitSyntheticSet(config)
        synset.load_state_dict(data["field_state_dict"])
        synset.eval()
        with torch.no_grad():
            images, labels = synset.decode()
        stored_total = sum(
            tensor.numel()
            for name, tensor in data["field_state_dict"].items()
            if name.startswith("fields.") and torch.is_floating_point(tensor)
        )
        stored_per_class = stored_total / float(config["num_classes"])
        return images.float(), labels.long(), stored_per_class, budget

    images = data["images"].float()
    labels = data["labels"].long()
    num_classes = int(metadata.get("num_classes", int(labels.max().item()) + 1))
    stored_per_class = images.numel() / float(num_classes)
    return images, labels, stored_per_class, budget


def train_eval_once(
    images: torch.Tensor,
    labels: torch.Tensor,
    test_loader: DataLoader,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, float]:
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
    flip_correct = 0
    total = 0
    nll_total = 0.0
    class_correct = torch.zeros(10, dtype=torch.float64)
    class_total = torch.zeros(10, dtype=torch.float64)
    net.eval()
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            logits = net(x)
            pred = logits.argmax(1)
            correct += int((pred == y).sum().item())
            nll_total += float(F.cross_entropy(logits, y, reduction="sum").item())
            flip_pred = net(torch.flip(x, dims=(-1,))).argmax(1)
            flip_correct += int((flip_pred == y).sum().item())
            total += int(y.numel())
            for cls in range(class_total.numel()):
                mask = y == cls
                class_total[cls] += int(mask.sum().item())
                class_correct[cls] += int((pred[mask] == cls).sum().item())
    valid = class_total > 0
    class_acc = 100.0 * class_correct[valid] / class_total[valid]
    return {
        "test_accuracy": 100.0 * correct / total,
        "test_nll": nll_total / total,
        "worst_class_accuracy": float(class_acc.min().item()),
        "horizontal_flip_accuracy": 100.0 * flip_correct / total,
    }


def evaluate_artifact(path: Path, args: argparse.Namespace) -> dict[str, float]:
    data = torch.load(path, map_location="cpu")
    images, labels, stored_per_class, budget = load_artifact_images(data)
    if stored_per_class > budget * (1.0 + 1e-6):
        raise ValueError(
            f"{path} exceeds the storage budget: {stored_per_class:.1f} stored values per class > {budget:.1f}"
        )
    test_set = load_cifar10(args.data_root, train=False)
    test_loader = DataLoader(test_set, batch_size=args.test_batch, shuffle=False, num_workers=2)
    evals = [train_eval_once(images, labels, test_loader, args.seed + i, args) for i in range(args.num_eval)]
    accs = [metrics["test_accuracy"] for metrics in evals]
    mean = float(sum(accs) / len(accs))
    variance = sum((x - mean) ** 2 for x in accs) / len(accs)
    averaged = {
        metric: float(sum(run[metric] for run in evals) / len(evals))
        for metric in ("test_nll", "worst_class_accuracy", "horizontal_flip_accuracy")
    }
    num_classes = int(labels.max().item()) + 1
    return {
        "test_accuracy": mean,
        "test_accuracy_std": float(variance**0.5),
        **averaged,
        "stored_parameters_per_class": stored_per_class,
        "budget_ratio_vs_input_ipc": stored_per_class / budget,
        "decoded_instances_per_class": float(len(labels) / num_classes),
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
