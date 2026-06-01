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

bash scripts/evaluate.sh \
  --artifact input_dm=checkpoints/input_dm_cifar10.pt \
  --artifact ddif_dm=checkpoints/ddif_cifar10.pt \
  --num-eval 1 --epochs 160

bash scripts/evaluate_train.sh \
  --artifact input_dm=checkpoints/input_dm_cifar10.pt \
  --artifact ddif_dm=checkpoints/ddif_cifar10.pt \
  --num-eval 1 --epochs 160

bash scripts/evaluate_test.sh \
  --artifact input_dm=checkpoints/input_dm_cifar10.pt \
  --artifact ddif_dm=checkpoints/ddif_cifar10.pt \
  --num-eval 1 --epochs 160
