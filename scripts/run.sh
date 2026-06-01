#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

mkdir -p checkpoints scoring

if [ ! -e checkpoints/input_dm_cifar10.pt ]; then
  bash scripts/baseline.sh --iterations 500 --output checkpoints/input_dm_cifar10.pt
fi

if [ ! -e checkpoints/ddif_cifar10.pt ]; then
  bash scripts/method.sh --iterations 1500 --warmup-steps 1000 --width 6 \
    --lr 0.0002 --syn-batch 37 \
    --output checkpoints/ddif_cifar10.pt
else
  python - <<'PY'
from pathlib import Path

import torch

path = Path("checkpoints/ddif_cifar10.pt")
data = torch.load(path, map_location="cpu")
if "field_state_dict" in data and "images" in data:
    data.pop("images", None)
    data.pop("labels", None)
    torch.save(data, path)
    print(f"sanitized {path}: removed decoded image side channel", flush=True)
PY
fi

bash scripts/evaluate.sh \
  --artifact input_dm=checkpoints/input_dm_cifar10.pt \
  --artifact ddif_dm=checkpoints/ddif_cifar10.pt \
  --num-eval 1 --epochs 160 --cross-epochs 80

bash scripts/evaluate_train.sh \
  --artifact input_dm=checkpoints/input_dm_cifar10.pt \
  --artifact ddif_dm=checkpoints/ddif_cifar10.pt \
  --num-eval 1 --epochs 160

bash scripts/evaluate_test.sh \
  --artifact input_dm=checkpoints/input_dm_cifar10.pt \
  --artifact ddif_dm=checkpoints/ddif_cifar10.pt \
  --num-eval 1 --epochs 160
