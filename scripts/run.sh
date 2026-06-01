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

# Paper-style DDiF: warm-start neural fields by reconstruction, then optimize
# only the distribution-matching distillation loss under the IPC=1 storage
# budget. Width 6 gives 37 decoded fields per class, matching the reference
# CIFAR-10 budget calculation more closely than the diagnostic width-8 run.
bash scripts/method.sh --iterations 1500 --warmup-steps 1000 --width 6 \
  --lr 0.0002 --syn-batch 37 \
  --output checkpoints/ddif_cifar10.pt
bash scripts/evaluate.sh \
  --artifact input_dm=checkpoints/input_dm_cifar10.pt \
  --artifact ddif_dm=checkpoints/ddif_cifar10.pt \
  --num-eval 1 --epochs 160
