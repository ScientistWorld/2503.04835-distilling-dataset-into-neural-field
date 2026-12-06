"""Input-sized ("Vanilla") distribution-matching baseline: one optimised 3x32x32 image per
class, same DM objective as the DDiF run (fresh ConvNetD3 per iteration, 256 real images
per class, Siamese DSA), with the original DM optimiser (SGD, lr 1.0, momentum 0.5,
20,000 iterations)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from data.augment import dsa
from data.cifar import class_indices, load_cifar10
from method.networks import ConvNet

NUM_CLASSES = 10


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device(args.device)
    t0 = time.time()
    train_set = load_cifar10(args.data_root, split="train")
    images = train_set.images.to(device)
    by_class = [idx.to(device) for idx in class_indices(train_set.labels)]
    n_min = min(len(idx) for idx in by_class)
    class_idx_mat = torch.stack([idx[:n_min] for idx in by_class])

    init = torch.cat([images[idx[torch.randperm(len(idx), device=device)[: args.ipc]]] for idx in by_class])
    synthetic = torch.nn.Parameter(init.clone())
    labels = torch.arange(NUM_CLASSES).repeat_interleave(args.ipc)
    optimizer = torch.optim.SGD([synthetic], lr=args.lr, momentum=0.5)
    rb = args.real_batch
    groups = torch.cat([torch.arange(NUM_CLASSES).repeat_interleave(rb), labels])
    use_dsa = args.dsa != "none"

    for it in range(1, args.iterations + 1):
        net = ConvNet(width=args.net_width).to(device)
        for p in net.parameters():
            p.requires_grad_(False)
        perm = torch.rand(NUM_CLASSES, n_min, device=device).argsort(dim=1)[:, :rb]
        real = images[class_idx_mat.gather(1, perm).reshape(-1)]
        batch = torch.cat([real, synthetic], dim=0)
        if use_dsa:
            batch = dsa(batch, groups, NUM_CLASSES)
        with torch.no_grad():
            f_real = net.embed(batch[: real.shape[0]])
        f_syn = net.embed(batch[real.shape[0]:])
        mean_real = f_real.view(NUM_CLASSES, rb, -1).mean(dim=1)
        mean_syn = f_syn.view(NUM_CLASSES, args.ipc, -1).mean(dim=1)
        loss = (mean_real - mean_syn).pow(2).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if it % args.log_every == 0 or it == 1:
            print(json.dumps({"iteration": it, "dm_loss": float(loss.detach().cpu()), "sec": round(time.time() - t0, 1)}), flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "images": synthetic.detach().cpu(),
            "labels": labels.cpu(),
            "metadata": {"method": "input_dm", "dataset": "cifar10", "ipc": args.ipc,
                         "args": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str))}},
        },
        output,
    )
    print(json.dumps({"saved": str(output), "sec": round(time.time() - t0, 1)}), flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/downloads")
    parser.add_argument("--output", default="checkpoints/input_dm.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ipc", type=int, default=1)
    parser.add_argument("--net-width", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--real-batch", type=int, default=256)
    parser.add_argument("--dsa", default="color_crop_cutout_flip_scale_rotate")
    parser.add_argument("--log-every", type=int, default=1000)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
