"""DDiF (Distilling Dataset into Neural Field) with the distribution-matching (DM) loss.

Paper setting reproduced here (CIFAR-10, IPC=1, budget = one 3x32x32 image per class):
  * one SIREN neural field per decoded instance: 2 layers, width 6, w0_initial=30, w0=10
    -> 81 parameters per field, 37 fields per class (Table 8);
  * warm-up: each field is fitted to one random real image of its class with Adam,
    5,000 steps at lr 5e-4 (Sec. 3.2 / App. B.4);
  * distillation: DM objective of the official DDiF code -- every iteration a freshly
    initialised ConvNetD3; per class, the mean embedding of 256 real images is matched to
    the mean embedding of all decoded fields of that class, both passed through the same
    differentiable Siamese augmentation (DSA); Adam on the field parameters;
    20,000 iterations (App. B.4), field lr 5e-4 (chosen on the dev slice).

Optional ``--pool-size > 0`` turns on a model pool of partially trained ConvNets as the
feature extractors (an improved-DM variant used to probe the benchmark's headroom).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data.augment import dsa
from data.cifar import class_indices, load_cifar10
from method.ddif_core import BUDGET_TOTAL, NUM_CLASSES, FieldBank, coordinate_grid, max_fields_per_class
from method.networks import ConvNet


def warm_up(bank: FieldBank, targets: torch.Tensor, coords: torch.Tensor, steps: int, lr: float) -> float:
    """Fit every field to its real image (Eq. 2). One Adam over the stacked fields with the
    per-field MSE losses summed is identical to independent per-field optimisers."""
    target_values = targets.permute(0, 2, 3, 1).reshape(targets.shape[0], -1, targets.shape[1])
    optim = torch.optim.Adam(bank.parameters(), lr=lr)
    per_field = torch.zeros(targets.shape[0], device=targets.device)
    for _ in range(steps):
        optim.zero_grad(set_to_none=True)
        per_field = (bank(coords) - target_values).pow(2).mean(dim=(1, 2))
        per_field.sum().backward()
        optim.step()
    return float(per_field.detach().mean().cpu())


def new_net(args, device) -> ConvNet:
    return ConvNet(width=args.net_width).to(device)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device(args.device)
    t0 = time.time()

    train_set = load_cifar10(args.data_root, split="train")
    images = train_set.images.to(device)
    labels = train_set.labels.to(device)
    by_class = [idx.to(device) for idx in class_indices(train_set.labels)]
    n_min = min(len(idx) for idx in by_class)
    class_idx_mat = torch.stack([idx[:n_min] for idx in by_class])  # [10, n_min]

    dpc = args.decoded_per_class or max_fields_per_class(args.width, args.layers, args.ipc)
    bank = FieldBank(NUM_CLASSES * dpc, dim_hidden=args.width, num_layers=args.layers, w0_initial=args.w0_initial, w0=args.w0).to(device)
    if bank.stored_values > args.ipc * BUDGET_TOTAL:
        raise ValueError(f"{bank.stored_values} stored values exceed the budget {args.ipc * BUDGET_TOTAL}")
    coords = coordinate_grid(32, 32, device)

    # Warm-up initialisation from randomly selected real images of each class.
    picks = torch.cat([idx[torch.randperm(len(idx), device=device)[:dpc]] for idx in by_class])
    warm_loss = warm_up(bank, images[picks], coords, args.warmup_steps, args.warmup_lr)
    print(json.dumps({"warmup_steps": args.warmup_steps, "warmup_mse": warm_loss, "decoded_per_class": dpc,
                      "stored_values": bank.stored_values, "sec": round(time.time() - t0, 1)}), flush=True)

    optimizer = torch.optim.Adam(bank.parameters(), lr=args.lr)
    rb = args.real_batch
    sb = dpc if args.syn_batch <= 0 else min(args.syn_batch, dpc)
    groups = torch.cat([torch.arange(NUM_CLASSES).repeat_interleave(rb), torch.arange(NUM_CLASSES).repeat_interleave(sb)])
    syn_labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(sb)
    use_dsa = args.dsa != "none"

    pool, pool_opt, pool_age = [], [], []
    if args.pool_size > 0:
        for _ in range(args.pool_size):
            net = new_net(args, device)
            pool.append(net)
            pool_opt.append(torch.optim.SGD(net.parameters(), lr=args.pool_lr, momentum=0.9, weight_decay=5e-4))
            pool_age.append(0)

    for it in range(1, args.iterations + 1):
        if pool:
            j = int(torch.randint(0, len(pool), (1,)).item())
            net = pool[j]
        else:
            net = new_net(args, device)
        for p in net.parameters():
            p.requires_grad_(False)

        perm = torch.rand(NUM_CLASSES, n_min, device=device).argsort(dim=1)[:, :rb]
        real = images[class_idx_mat.gather(1, perm).reshape(-1)]
        if sb == dpc:
            syn = bank.decode(32, coords=coords)
        else:
            sel = torch.cat([c * dpc + torch.randperm(dpc, device=device)[:sb] for c in range(NUM_CLASSES)])
            syn = bank.decode(32, idx=sel, coords=coords)
        batch = torch.cat([real, syn], dim=0)
        if use_dsa:
            batch = dsa(batch, groups, NUM_CLASSES)
        real_aug, syn_aug = batch[: real.shape[0]], batch[real.shape[0]:]
        with torch.no_grad():
            f_real = net.embed(real_aug)
        f_syn = net.embed(syn_aug)
        mean_real = f_real.view(NUM_CLASSES, rb, -1).mean(dim=1)
        mean_syn = f_syn.view(NUM_CLASSES, sb, -1).mean(dim=1)
        dm_loss = (mean_real - mean_syn).pow(2).sum()
        loss = dm_loss
        if pool and args.ce_weight > 0:
            # sum over classes of the per-class mean cross-entropy of the synthetic images
            ce = F.cross_entropy(net.classifier(f_syn), syn_labels, reduction="sum") / sb
            loss = loss + args.ce_weight * ce

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if pool:
            k = int(torch.randint(0, len(pool), (1,)).item())
            tnet = pool[k]
            for p in tnet.parameters():
                p.requires_grad_(True)
            for _ in range(args.pool_steps):
                bidx = torch.randint(0, images.shape[0], (args.pool_batch,), device=device)
                xb = dsa(images[bidx]) if use_dsa else images[bidx]
                pl = F.cross_entropy(tnet(xb), labels[bidx])
                pool_opt[k].zero_grad(set_to_none=True)
                pl.backward()
                pool_opt[k].step()
            pool_age = [a + 1 for a in pool_age]
            if it % args.pool_refresh == 0:
                oldest = max(range(len(pool)), key=lambda i: pool_age[i])
                pool[oldest] = new_net(args, device)
                pool_opt[oldest] = torch.optim.SGD(pool[oldest].parameters(), lr=args.pool_lr, momentum=0.9, weight_decay=5e-4)
                pool_age[oldest] = 0

        if it % args.log_every == 0 or it == 1:
            print(json.dumps({"iteration": it, "dm_loss": float(dm_loss.detach().cpu()), "loss": float(loss.detach().cpu()),
                              "sec": round(time.time() - t0, 1)}), flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "field_state_dict": bank.export_state_dict(),
            "field_config": bank.field_config(dpc),
            "metadata": {
                "method": "ddif_dm",
                "dataset": "cifar10",
                "ipc": args.ipc,
                "args": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str))},
            },
        },
        output,
    )
    print(json.dumps({"saved": str(output), "sec": round(time.time() - t0, 1)}), flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/downloads")
    parser.add_argument("--output", default="checkpoints/ddif_dm.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ipc", type=int, default=1)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--width", type=int, default=6)
    parser.add_argument("--w0-initial", type=float, default=30.0)
    parser.add_argument("--w0", type=float, default=10.0)
    parser.add_argument("--decoded-per-class", type=int, default=None)
    parser.add_argument("--net-width", type=int, default=128)
    parser.add_argument("--warmup-steps", type=int, default=5000)
    parser.add_argument("--warmup-lr", type=float, default=5e-4)
    parser.add_argument("--iterations", type=int, default=20000)
    # Adam lr of the field parameters during distillation. The paper gives no DM value for
    # CIFAR-10; 5e-4 was chosen on the dev slice from {5e-5, 1e-4, 2e-4, 5e-4, 1e-3}
    # (redteam/hardening/chosen_lr.json) and is the reference configuration.
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--real-batch", type=int, default=256)
    parser.add_argument("--syn-batch", type=int, default=0, help="0 = all decoded fields of a class")
    parser.add_argument("--dsa", default="color_crop_cutout_flip_scale_rotate", help="'none' disables augmentation")
    parser.add_argument("--pool-size", type=int, default=0)
    parser.add_argument("--pool-steps", type=int, default=2)
    parser.add_argument("--pool-batch", type=int, default=256)
    parser.add_argument("--pool-lr", type=float, default=0.01)
    parser.add_argument("--pool-refresh", type=int, default=50)
    parser.add_argument("--ce-weight", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=500)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
