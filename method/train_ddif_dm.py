from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from data.cifar import class_indices, load_cifar10
from data.training_utils import random_crop_flip, sample_by_class, set_seed
from eval.models import ConvNet
from method.ddif_core import DDiFSyntheticSet, coordinate_grid


def warm_start_fields(
    synset: DDiFSyntheticSet,
    train_images: torch.Tensor,
    indices_by_class: list[torch.Tensor],
    steps: int,
    lr: float,
) -> list[torch.Tensor]:
    device = train_images.device
    coords = coordinate_grid(synset.image_size, synset.image_size, device)
    optims = [torch.optim.Adam(field.parameters(), lr=lr) for field in synset.fields]
    targets = []
    for cls in range(synset.num_classes):
        picks = indices_by_class[cls][torch.randperm(len(indices_by_class[cls]), device=device)[: synset.decoded_per_class]]
        if len(picks) < synset.decoded_per_class:
            picks = indices_by_class[cls][torch.randint(0, len(indices_by_class[cls]), (synset.decoded_per_class,), device=device)]
        targets.extend(train_images[picks].unbind(0))
    target_values = [img.permute(1, 2, 0).reshape(-1, synset.channels) for img in targets]
    for _ in range(steps):
        for field, optim, values in zip(synset.fields, optims, target_values, strict=True):
            optim.zero_grad(set_to_none=True)
            loss = F.mse_loss(field(coords), values)
            loss.backward()
            optim.step()
    return target_values


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = load_cifar10(args.data_root, train=True)
    train_images = train_set.images.to(device)
    train_labels = train_set.labels.to(device)
    indices_by_class = class_indices(train_labels.cpu())
    indices_by_class = [idx.to(device) for idx in indices_by_class]

    synset = DDiFSyntheticSet(
        ipc=args.ipc,
        image_size=32,
        dim_hidden=args.width,
        num_layers=args.layers,
        decoded_per_class=args.decoded_per_class,
    ).to(device)
    warm_targets = warm_start_fields(synset, train_images, indices_by_class, args.warmup_steps, args.warmup_lr)
    optimizer = torch.optim.Adam(synset.parameters(), lr=args.lr)
    coords = coordinate_grid(synset.image_size, synset.image_size, device)

    for it in range(1, args.iterations + 1):
        net = ConvNet(width=args.net_width).to(device)
        net.eval()
        for param in net.parameters():
            param.requires_grad_(False)

        total_loss = torch.zeros((), device=device)
        for cls in range(10):
            real = sample_by_class(train_images, indices_by_class, cls, args.real_batch)
            start = cls * synset.decoded_per_class
            available = torch.arange(start, start + synset.decoded_per_class, device=device)
            pick = available[torch.randperm(len(available), device=device)[: min(args.syn_batch, len(available))]]
            synthetic, _ = synset.decode(pick)
            aug_seed = int(torch.randint(0, 2**30, (1,), device=device).item())
            real_aug = random_crop_flip(real, aug_seed)
            syn_aug = random_crop_flip(synthetic, aug_seed)
            real_feat = net.embed(real_aug).detach()
            syn_feat = net.embed(syn_aug)
            total_loss = total_loss + (real_feat.mean(0) - syn_feat.mean(0)).pow(2).sum()

        distill_loss = total_loss / 10.0
        loss = distill_loss
        if args.reconstruction_weight > 0:
            anchor_count = min(args.anchor_batch, len(synset.fields))
            anchor_indices = torch.randperm(len(synset.fields), device=device)[:anchor_count]
            rec_loss = torch.zeros((), device=device)
            for field_idx in anchor_indices.tolist():
                rec_loss = rec_loss + F.mse_loss(synset.fields[field_idx](coords), warm_targets[field_idx])
            loss = loss + args.reconstruction_weight * (rec_loss / anchor_count)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if it % args.log_every == 0 or it == 1:
            print(json.dumps({"iteration": it, "dm_loss": float(distill_loss.detach().cpu()), "loss": float(loss.detach().cpu())}), flush=True)

    images, labels = synset.decode()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "images": images.detach().cpu(),
            "labels": labels.detach().cpu(),
            "field_state_dict": {key: value.detach().cpu() for key, value in synset.state_dict().items()},
            "field_config": {
                "num_classes": synset.num_classes,
                "channels": synset.channels,
                "image_size": synset.image_size,
                "dim_hidden": args.width,
                "num_layers": args.layers,
                "w0_initial": 30.0,
                "w0": 10.0,
                "decoded_per_class": synset.decoded_per_class,
                "coordinate_range": [-1.0, 1.0],
            },
            "metadata": {
                "method": "ddif_dm",
                "dataset": "cifar10",
                "ipc": args.ipc,
                "decoded_instances_per_class": synset.decoded_per_class,
                "stored_parameters_total": synset.stored_parameters_total,
                "stored_parameters_per_class": synset.stored_parameters_total / 10,
                "input_sized_budget_per_class": args.ipc * 3 * 32 * 32,
                "params_per_field": synset.params_per_field,
                "reconstruction_weight": args.reconstruction_weight,
            },
        },
        output,
    )
    print(f"saved {output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/downloads")
    parser.add_argument("--output", default="checkpoints/ddif_cifar10.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ipc", type=int, default=1)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--width", type=int, default=6)
    parser.add_argument("--decoded-per-class", type=int, default=None)
    parser.add_argument("--net-width", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--warmup-lr", type=float, default=5e-4)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--real-batch", type=int, default=64)
    parser.add_argument("--syn-batch", type=int, default=16)
    parser.add_argument("--reconstruction-weight", type=float, default=0.0)
    parser.add_argument("--anchor-batch", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=25)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
