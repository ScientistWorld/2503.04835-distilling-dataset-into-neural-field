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

bash scripts/baseline.sh --iterations 500 --output checkpoints/input_dm_cifar10.pt

# Compare a pure warm-start field artifact against a regularized distillation
# run. The regularizer keeps decoded fields close to their warm-started real
# image targets while the DM objective optimizes class feature statistics.
bash scripts/method.sh --iterations 0 --warmup-steps 300 --width 8 --output checkpoints/ddif_warmup_w8_cifar10.pt
bash scripts/method.sh --iterations 800 --warmup-steps 300 --width 8 \
  --reconstruction-weight 0.05 --anchor-batch 24 \
  --output checkpoints/ddif_cifar10.pt
bash scripts/evaluate.sh \
  --artifact input_dm=checkpoints/input_dm_cifar10.pt \
  --artifact ddif_warmup=checkpoints/ddif_warmup_w8_cifar10.pt \
  --artifact ddif_dm=checkpoints/ddif_cifar10.pt \
  --num-eval 1 --epochs 160
