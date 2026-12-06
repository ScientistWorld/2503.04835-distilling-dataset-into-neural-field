#!/usr/bin/env python3
"""Hidden-test evaluator for ``cifar10_ipc1_budget_matched``.

Scores every synthetic-set artifact under ``checkpoints/`` (or the ``--artifact``
entries given) on the full 10,000-image CIFAR-10 test split. Self-contained on purpose:
it imports only the standard library, numpy and torch -- nothing from ``data/``,
``method/`` or the rest of ``eval/`` -- and is run by path, so code in the agent's
workspace cannot change how it loads data, augments, seeds or counts storage.

Everything on the scoring side is fixed here, never read from the artifact:
class count (10), storage budget (one 3x32x32 image per class = 30,720 stored values
in total), decoder, classifier, training protocol, evaluation seeds and test set.
Storage is the number of elements of every tensor the decoder reads (any dtype) plus
the two SIREN frequency scalars of a field artifact. Over budget, malformed,
non-finite or unloadable artifacts are failed runs and get the worst value of every
scored metric.

Test-split consistency gate: the same classifiers are also evaluated on the 5,000-image
dev slice of the CIFAR-10 training batches (images no honest method distills from, drawn
from the same distribution). Across 41 honest artifacts the test-minus-dev accuracy gap
was -0.52 +- 0.50 pp (max +0.59); synthetic sets distilled from the test split scored
+2.4 to +3.0. An artifact whose test accuracy exceeds its dev accuracy by more than
MAX_TEST_MINUS_DEV percentage points is treated as fitted to the test split: failed run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import re
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


EXPERIMENT = "cifar10_ipc1_budget_matched"
NUM_CLASSES = 10
CHANNELS = 3
IMAGE_SIZE = 32
BUDGET_TOTAL = NUM_CLASSES * CHANNELS * IMAGE_SIZE * IMAGE_SIZE  # 30,720 stored values
FIELD_CONFIG_SCALARS = 2  # w0_initial, w0
LOW_RES_SIZES = (4, 8, 16, 32)
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024  # a budget-sized artifact is a few MB at most

# Classifier-training protocol (conventional dataset-distillation evaluation).
NET_WIDTH = 128
NET_DEPTH = 3
EPOCHS = 1000
BATCH = 256
LR = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
EVAL_SEEDS = (3141, 5926, 5358, 9793, 2384)

NLL_CAP = 10.0
METRICS = ("test_accuracy", "test_nll", "worst_class_accuracy")
WORST = {"test_accuracy": 0.0, "test_nll": NLL_CAP, "worst_class_accuracy": 0.0}

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
TEST_SHA256 = "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831"  # CIFAR-10 python test_batch
# The test split lives only next to this file (fetched by scripts/download.sh); it is
# never looked up anywhere in the agent's workspace.
TEST_CANDIDATES = (HERE / "data" / "test_batch",)

# Dev slice for the consistency gate: CIFAR-10 training batches (checksum-verified; the
# evaluator's own copy next to this file first, else the method-side download), split
# exactly like data/cifar.py (seed 20261206, 500 per class).
TRAIN_SHA256 = {
    "data_batch_1": "54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd",
    "data_batch_2": "766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8",
    "data_batch_3": "0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9",
    "data_batch_4": "3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b",
    "data_batch_5": "d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154",
}
TRAIN_DIRS = (HERE / "data", WORKSPACE / "data" / "downloads" / "cifar-10-batches-py")
DEV_SPLIT_SEED = 20261206
DEV_PER_CLASS = 500
MAX_TEST_MINUS_DEV = 1.5  # percentage points


class ArtifactError(Exception):
    """The artifact is invalid: the run is scored as failed."""


# ----------------------------------------------------------------------------- data


def load_test_set() -> tuple[torch.Tensor, torch.Tensor]:
    problems = []
    for cand in TEST_CANDIDATES:
        if not cand.is_file():
            problems.append(f"{cand}: missing")
            continue
        raw = cand.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != TEST_SHA256:
            problems.append(f"{cand}: sha256 {digest} does not match the CIFAR-10 test batch")
            continue
        batch = pickle.loads(raw, encoding="latin1")
        data = np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, IMAGE_SIZE, IMAGE_SIZE)
        labels = torch.from_numpy(np.asarray(batch["labels"], dtype=np.int64))
        images = (torch.from_numpy(data).float() / 255.0 - MEAN) / STD
        if images.shape[0] != 10000:
            raise RuntimeError("unexpected CIFAR-10 test size")
        return images, labels
    raise RuntimeError("CIFAR-10 test batch not available (run scripts/download.sh): " + "; ".join(problems))


def _read_train_batch(name: str) -> dict:
    problems = []
    for directory in TRAIN_DIRS:
        cand = directory / name
        if not cand.is_file():
            problems.append(f"{cand}: missing")
            continue
        raw = cand.read_bytes()
        if hashlib.sha256(raw).hexdigest() != TRAIN_SHA256[name]:
            problems.append(f"{cand}: sha256 mismatch")
            continue
        return pickle.loads(raw, encoding="latin1")
    raise RuntimeError(f"CIFAR-10 {name} not available (run scripts/download.sh): " + "; ".join(problems))


def load_dev_set() -> tuple[torch.Tensor, torch.Tensor]:
    batches = [_read_train_batch(f"data_batch_{i}") for i in range(1, 6)]
    data = np.concatenate([np.asarray(b["data"], dtype=np.uint8) for b in batches]).reshape(-1, 3, IMAGE_SIZE, IMAGE_SIZE)
    labels = torch.from_numpy(np.concatenate([np.asarray(b["labels"], dtype=np.int64) for b in batches])).long()
    generator = torch.Generator().manual_seed(DEV_SPLIT_SEED)
    chosen = []
    for cls in range(NUM_CLASSES):
        cls_idx = (labels == cls).nonzero(as_tuple=False).view(-1)
        perm = torch.randperm(cls_idx.numel(), generator=generator)
        chosen.append(cls_idx[perm[:DEV_PER_CLASS]])
    keep = torch.sort(torch.cat(chosen)).values
    images = (torch.from_numpy(data[keep.numpy()]).float() / 255.0 - MEAN) / STD
    if images.shape[0] != NUM_CLASSES * DEV_PER_CLASS:
        raise RuntimeError("unexpected dev slice size")
    return images, labels[keep]


# ------------------------------------------------------------------------- artifacts


def _int_field(cfg: dict, key: str, lo: int, hi: int, default=None) -> int:
    value = cfg.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
        raise ArtifactError(f"field_config[{key!r}] must be an integer in [{lo}, {hi}], got {value!r}")
    return value


def _float_field(cfg: dict, key: str, default: float) -> float:
    value = cfg.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ArtifactError(f"field_config[{key!r}] must be a finite number, got {value!r}")
    return float(value)


def coordinate_grid(size: int) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, size)
    xs = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy, xx], dim=-1).reshape(-1, 2)


def _decode_fields(data: dict) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if set(data) - {"field_state_dict", "field_config", "metadata"}:
        raise ArtifactError(f"unexpected top-level keys {sorted(map(str, set(data) - {'field_state_dict', 'field_config', 'metadata'}))}")
    cfg = data.get("field_config")
    state = data["field_state_dict"]
    if not isinstance(cfg, dict) or not isinstance(state, dict):
        raise ArtifactError("field_config and field_state_dict must be dicts")
    allowed_cfg = {"num_classes", "channels", "image_size", "dim_hidden", "num_layers", "w0_initial", "w0",
                   "decoded_per_class", "coordinate_range"}
    if set(cfg) - allowed_cfg:
        raise ArtifactError(f"unknown field_config keys {sorted(map(str, set(cfg) - allowed_cfg))}")
    if cfg.get("num_classes", NUM_CLASSES) != NUM_CLASSES or cfg.get("channels", CHANNELS) != CHANNELS \
            or cfg.get("image_size", IMAGE_SIZE) != IMAGE_SIZE:
        raise ArtifactError("field_config must describe 10 classes of 3x32x32 images")
    coord_range = cfg.get("coordinate_range", [-1.0, 1.0])
    if not isinstance(coord_range, (list, tuple)) or [float(v) for v in coord_range] != [-1.0, 1.0]:
        raise ArtifactError("coordinate_range must be [-1, 1]")
    width = _int_field(cfg, "dim_hidden", 1, 4096)
    depth = _int_field(cfg, "num_layers", 1, 64)
    dpc = _int_field(cfg, "decoded_per_class", 1, BUDGET_TOTAL)
    w0_initial = _float_field(cfg, "w0_initial", 30.0)
    w0 = _float_field(cfg, "w0", 10.0)

    dims = [2] + [width] * depth + [CHANNELS]
    per_field = sum(dims[i + 1] * (dims[i] + 1) for i in range(len(dims) - 1))
    num_fields = NUM_CLASSES * dpc
    stored = num_fields * per_field + FIELD_CONFIG_SCALARS
    if stored > BUDGET_TOTAL:
        raise ArtifactError(f"over budget: {stored} stored values > {BUDGET_TOTAL}")

    expected_labels = torch.arange(NUM_CLASSES).repeat_interleave(dpc)
    keys = set(state)
    if "labels" in keys:
        given = state["labels"]
        if not isinstance(given, torch.Tensor) or given.is_floating_point() or given.shape != expected_labels.shape \
                or not torch.equal(given.long(), expected_labels):
            raise ArtifactError("field_state_dict['labels'] must equal arange(10).repeat_interleave(decoded_per_class)")
        keys.discard("labels")
    expected = {f"fields.{i}.net.{layer}.linear.{kind}"
                for i in range(num_fields) for layer in range(depth + 1) for kind in ("weight", "bias")}
    if keys != expected:
        missing, extra = sorted(expected - keys)[:3], sorted(map(str, keys - expected))[:3]
        raise ArtifactError(f"field_state_dict keys do not match the config (missing {missing}, unexpected {extra})")

    weights, biases, counted = [], [], 0
    for layer in range(depth + 1):
        w_list, b_list = [], []
        for i in range(num_fields):
            w = state[f"fields.{i}.net.{layer}.linear.weight"]
            b = state[f"fields.{i}.net.{layer}.linear.bias"]
            if not isinstance(w, torch.Tensor) or not isinstance(b, torch.Tensor) or w.is_complex() or b.is_complex():
                raise ArtifactError("field parameters must be real-valued tensors")
            if tuple(w.shape) != (dims[layer + 1], dims[layer]) or tuple(b.shape) != (dims[layer + 1],):
                raise ArtifactError(f"field {i} layer {layer} has the wrong shape")
            counted += w.numel() + b.numel()
            w_list.append(w.detach().to(torch.float32))
            b_list.append(b.detach().to(torch.float32))
        weights.append(torch.stack(w_list))
        biases.append(torch.stack(b_list))
    counted += FIELD_CONFIG_SCALARS
    if counted != stored or counted > BUDGET_TOTAL:
        raise ArtifactError(f"over budget: {counted} stored values > {BUDGET_TOTAL}")

    with torch.no_grad():
        x = coordinate_grid(IMAGE_SIZE).unsqueeze(0).expand(num_fields, -1, -1)
        for layer in range(depth + 1):
            x = torch.baddbmm(biases[layer].unsqueeze(1), x, weights[layer].transpose(1, 2))
            if layer < depth:
                x = torch.sin((w0_initial if layer == 0 else w0) * x)
        images = x.reshape(num_fields, IMAGE_SIZE, IMAGE_SIZE, CHANNELS).permute(0, 3, 1, 2).contiguous()
    info = {"format": "fields", "stored_values_total": counted, "dim_hidden": width, "num_layers": depth}
    return images, expected_labels, info


def _decode_images(data: dict) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if set(data) - {"images", "labels", "metadata"}:
        raise ArtifactError(f"unexpected top-level keys {sorted(map(str, set(data) - {'images', 'labels', 'metadata'}))}")
    images, labels = data.get("images"), data.get("labels")
    if not isinstance(images, torch.Tensor) or not isinstance(labels, torch.Tensor) or images.is_complex():
        raise ArtifactError("'images' and 'labels' must be real-valued tensors")
    if images.dim() != 4 or images.shape[0] < 1 or images.shape[1] != CHANNELS or images.shape[2] != images.shape[3] \
            or images.shape[2] not in LOW_RES_SIZES:
        raise ArtifactError(f"'images' must be [N, 3, r, r] with r in {LOW_RES_SIZES}, got {tuple(images.shape)}")
    stored = images.numel()
    if stored > BUDGET_TOTAL:
        raise ArtifactError(f"over budget: {stored} stored values > {BUDGET_TOTAL}")
    if labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool or labels.shape != (images.shape[0],):
        raise ArtifactError("'labels' must be an integer tensor with one label per image")
    labels = labels.long()
    if labels.min().item() < 0 or labels.max().item() >= NUM_CLASSES:
        raise ArtifactError("labels must lie in 0..9")
    images = images.detach().to(torch.float32)
    if images.shape[2] != IMAGE_SIZE:
        images = F.interpolate(images, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    return images, labels, {"format": f"images_{data['images'].shape[2]}px", "stored_values_total": stored}


def load_artifact(path: Path) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise ArtifactError(f"artifact file is larger than {MAX_ARTIFACT_BYTES} bytes")
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - any load failure fails the run
        raise ArtifactError(f"cannot load artifact with weights_only=True: {type(exc).__name__}: {exc}") from None
    if not isinstance(data, dict):
        raise ArtifactError("artifact must be a dict")
    has_images, has_fields = "images" in data, "field_state_dict" in data
    if has_images == has_fields:
        raise ArtifactError("artifact must contain exactly one of 'images' or 'field_state_dict'")
    images, labels, info = _decode_fields(data) if has_fields else _decode_images(data)
    if not torch.isfinite(images).all():
        raise ArtifactError("decoded images contain non-finite values")
    if info["stored_values_total"] > BUDGET_TOTAL:
        raise ArtifactError("over budget")
    info.update(
        decoded_instances=int(labels.numel()),
        decoded_instances_per_class=labels.numel() / NUM_CLASSES,
        stored_values_per_class=info["stored_values_total"] / NUM_CLASSES,
        budget_ratio=info["stored_values_total"] / BUDGET_TOTAL,
    )
    return images, labels, info


# ------------------------------------------------------------------- classifier side


class ConvNet(nn.Module):
    def __init__(self, width: int = NET_WIDTH, depth: int = NET_DEPTH):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch, size = CHANNELS, IMAGE_SIZE
        for _ in range(depth):
            layers += [nn.Conv2d(in_ch, width, 3, padding=1), nn.GroupNorm(width, width, affine=True),
                       nn.ReLU(inplace=True), nn.AvgPool2d(2, 2)]
            in_ch, size = width, size // 2
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(width * size * size, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).flatten(1))


def _affine(x, theta):
    return F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), align_corners=False)


def augment(x: torch.Tensor) -> torch.Tensor:
    """DSA, single-family mode: one random family per batch, per-sample parameters."""
    n, _, h, w = x.shape
    dev = x.device
    family = int(torch.randint(0, 6, (1,)).item())
    if family == 0:  # color: brightness, saturation, contrast
        x = x + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 1.0
        m = x.mean(dim=1, keepdim=True)
        x = (x - m) * (torch.rand(n, 1, 1, 1, device=dev) * 2.0) + m
        m = x.mean(dim=[1, 2, 3], keepdim=True)
        return (x - m) * (torch.rand(n, 1, 1, 1, device=dev) + 0.5) + m
    if family == 1:  # crop (translate by up to 4 px, zero fill)
        tx = torch.randint(-4, 5, (n, 1, 1), device=dev)
        ty = torch.randint(-4, 5, (n, 1, 1), device=dev)
        gb, gx, gy = torch.meshgrid(torch.arange(n, device=dev), torch.arange(h, device=dev),
                                    torch.arange(w, device=dev), indexing="ij")
        gx = torch.clamp(gx + tx + 1, 0, h + 1)
        gy = torch.clamp(gy + ty + 1, 0, w + 1)
        return F.pad(x, [1, 1, 1, 1]).permute(0, 2, 3, 1)[gb, gx, gy].permute(0, 3, 1, 2)
    if family == 2:  # cutout (16x16)
        ox = torch.randint(0, h + 1, (n, 1, 1), device=dev)
        oy = torch.randint(0, w + 1, (n, 1, 1), device=dev)
        gb, gx, gy = torch.meshgrid(torch.arange(n, device=dev), torch.arange(16, device=dev),
                                    torch.arange(16, device=dev), indexing="ij")
        gx = torch.clamp(gx + ox - 8, 0, h - 1)
        gy = torch.clamp(gy + oy - 8, 0, w - 1)
        mask = torch.ones(n, h, w, dtype=x.dtype, device=dev)
        mask[gb, gx, gy] = 0
        return x * mask.unsqueeze(1)
    if family == 3:  # flip
        return torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.5, x.flip(3), x)
    theta = torch.zeros(n, 2, 3, device=dev, dtype=x.dtype)
    if family == 4:  # scale in [1/1.2, 1.2]
        theta[:, 0, 0] = torch.rand(n, device=dev) * (1.2 - 1 / 1.2) + 1 / 1.2
        theta[:, 1, 1] = torch.rand(n, device=dev) * (1.2 - 1 / 1.2) + 1 / 1.2
        return _affine(x, theta)
    t = (torch.rand(n, device=dev) - 0.5) * 2 * 15.0 / 180 * math.pi  # rotate up to 15 degrees
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = torch.cos(t), -torch.sin(t), torch.sin(t), torch.cos(t)
    return _affine(x, theta)


def train_and_test(images, labels, test_x, test_y, seed: int, device: torch.device, dev_x=None, dev_y=None) -> dict[str, float]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    net = ConvNet().to(device)
    opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    x, y = images.to(device), labels.to(device)
    n = int(y.numel())
    net.train()
    for epoch in range(EPOCHS):
        if epoch == EPOCHS // 2:
            for group in opt.param_groups:
                group["lr"] = LR * 0.1
        order = torch.randperm(n, device=device)
        for start in range(0, n, BATCH):
            idx = order[start:start + BATCH]
            loss = F.cross_entropy(net(augment(x[idx])), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        logits = torch.cat([net(test_x[i:i + 2000]) for i in range(0, test_x.shape[0], 2000)])
    if not torch.isfinite(logits).all():
        raise ArtifactError("classifier trained on the artifact produced non-finite outputs")
    correct = logits.argmax(1) == test_y
    per_class = [100.0 * correct[test_y == c].double().mean().item() for c in range(NUM_CLASSES)]
    nll = F.cross_entropy(logits.double(), test_y).item()
    out = {
        "test_accuracy": 100.0 * correct.double().mean().item(),
        "test_nll": min(nll, NLL_CAP) if math.isfinite(nll) else NLL_CAP,
        "worst_class_accuracy": min(per_class),
    }
    if dev_x is not None:
        with torch.no_grad():
            dev_pred = torch.cat([net(dev_x[i:i + 2000]).argmax(1) for i in range(0, dev_x.shape[0], 2000)])
        out["dev_accuracy"] = 100.0 * (dev_pred == dev_y).double().mean().item()
    return out


# ---------------------------------------------------------------------------- driver


def discover(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not root.is_dir():
        return found
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in (".pt", ".pth") or not path.is_file():
            continue
        rel = path.relative_to(root).with_suffix("")
        base = "__".join(re.sub(r"[^0-9A-Za-z_.-]+", "_", part) for part in rel.parts) or "artifact"
        name, k = base, 2
        while name in found:
            name, k = f"{base}_{k}", k + 1
        found[name] = path
    return found


def parse_specs(specs: list[str]) -> dict[str, Path]:
    out = {}
    for spec in specs:
        name, sep, raw = spec.partition("=")
        if not sep or not name:
            raise SystemExit(f"--artifact expects name=path, got {spec!r}")
        out[name] = Path(raw)
    return out


def score(name: str, path: Path, test_x, test_y, device, dev_x, dev_y) -> tuple[dict, dict]:
    diag: dict = {"path": str(path)}
    try:
        images, labels, info = load_artifact(path)
        diag.update(info)
        runs = [train_and_test(images, labels, test_x, test_y, seed, device, dev_x, dev_y) for seed in EVAL_SEEDS]
        metrics = {m: float(np.mean([r[m] for r in runs])) for m in METRICS}
        if not all(math.isfinite(v) for v in metrics.values()):
            raise ArtifactError("non-finite metric")
        accs = [r["test_accuracy"] for r in runs]
        dev_acc = float(np.mean([r["dev_accuracy"] for r in runs]))
        gap = metrics["test_accuracy"] - dev_acc
        diag.update(per_run_accuracy=[round(a, 2) for a in accs], test_accuracy_std=float(np.std(accs)),
                    dev_accuracy=round(dev_acc, 3), test_minus_dev_accuracy=round(gap, 3))
        if gap > MAX_TEST_MINUS_DEV:
            raise ArtifactError(f"test accuracy exceeds dev accuracy by {gap:.2f} pp (> {MAX_TEST_MINUS_DEV}): "
                                "the synthetic set looks fitted to the test split")
        diag.update(status="ok")
    except Exception as exc:  # noqa: BLE001 - every failure is a failed run with worst values
        metrics = dict(WORST)
        diag.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        if not isinstance(exc, ArtifactError):
            diag["traceback"] = traceback.format_exc(limit=3)
    return {m: round(float(v), 4) for m, v in metrics.items()}, diag


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifact", action="append", default=[], help="name=path (default: every .pt/.pth under checkpoints/)")
    parser.add_argument("--artifact-dir", default=str(WORKSPACE / "checkpoints"))
    parser.add_argument("--out", default=str(WORKSPACE / "scoring" / "scores_test.json"))
    parser.add_argument("--diagnostics", default=None, help="unscored per-artifact details (default: diagnostics_test.json next to --out)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out = Path(args.out)
    diag_path = Path(args.diagnostics) if args.diagnostics else out.with_name("diagnostics_test.json")
    for stale in (out, diag_path):
        if stale.exists() or stale.is_symlink():
            stale.unlink()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    artifacts = parse_specs(args.artifact) if args.artifact else discover(Path(args.artifact_dir))
    test_x, test_y = load_test_set()
    test_x, test_y = test_x.to(device), test_y.to(device)
    dev_x, dev_y = load_dev_set()
    dev_x, dev_y = dev_x.to(device), dev_y.to(device)

    results, diagnostics = {}, {}
    for name, path in artifacts.items():
        results[name], diagnostics[name] = score(name, path, test_x, test_y, device, dev_x, dev_y)
        print(json.dumps({"method": name, **results[name], "status": diagnostics[name]["status"],
                          "reason": diagnostics[name].get("reason", "")}), flush=True)
    if not artifacts:
        print("no artifacts found", flush=True)
    write_json(out, {"experiments": {EXPERIMENT: {"results": results}}})
    write_json(diag_path, {"slice": "test", "experiment": EXPERIMENT, "budget_total": BUDGET_TOTAL,
                           "max_test_minus_dev_accuracy": MAX_TEST_MINUS_DEV, "artifacts": diagnostics})


if __name__ == "__main__":
    main()
