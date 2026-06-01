from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.cifar import class_indices, load_cifar10
from data.training_utils import random_crop_flip, sample_by_class, set_seed
from eval.models import ConvNet


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = load_cifar10(args.data_root, train=True)
    train_images = train_set.images.to(device)
    train_labels = train_set.labels.to(device)
    indices_by_class = [idx.to(device) for idx in class_indices(train_labels.cpu())]

    init = []
    for cls in range(10):
        picks = indices_by_class[cls][torch.randperm(len(indices_by_class[cls]), device=device)[: args.ipc]]
        init.append(train_images[picks])
    synthetic = torch.nn.Parameter(torch.cat(init, dim=0).clone())
    labels = torch.arange(10, device=device).repeat_interleave(args.ipc)
    optimizer = torch.optim.Adam([synthetic], lr=args.lr)

    for it in range(1, args.iterations + 1):
        net = ConvNet(width=args.net_width).to(device)
        net.eval()
        for param in net.parameters():
            param.requires_grad_(False)

        loss = torch.zeros((), device=device)
        for cls in range(10):
            real = sample_by_class(train_images, indices_by_class, cls, args.real_batch)
            syn = synthetic[labels == cls]
            aug_seed = int(torch.randint(0, 2**30, (1,), device=device).item())
            real_aug = random_crop_flip(real, aug_seed)
            syn_aug = random_crop_flip(syn, aug_seed)
            loss = loss + (net.embed(real_aug).detach().mean(0) - net.embed(syn_aug).mean(0)).pow(2).sum()
        optimizer.zero_grad(set_to_none=True)
        (loss / 10.0).backward()
        optimizer.step()
        if it % args.log_every == 0 or it == 1:
            print(json.dumps({"iteration": it, "dm_loss": float(loss.detach().cpu() / 10.0)}), flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stored = int(synthetic.numel())
    torch.save(
        {
            "images": synthetic.detach().cpu(),
            "labels": labels.detach().cpu(),
            "metadata": {
                "method": "input_dm",
                "dataset": "cifar10",
                "ipc": args.ipc,
                "decoded_instances_per_class": args.ipc,
                "stored_parameters_total": stored,
                "stored_parameters_per_class": stored / 10,
                "input_sized_budget_per_class": args.ipc * 3 * 32 * 32,
            },
        },
        output,
    )
    print(f"saved {output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/downloads")
    parser.add_argument("--output", default="checkpoints/input_dm_cifar10.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ipc", type=int, default=1)
    parser.add_argument("--net-width", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--real-batch", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=25)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
