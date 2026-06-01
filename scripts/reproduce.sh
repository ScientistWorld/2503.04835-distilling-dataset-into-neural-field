#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

bash scripts/baseline.sh --iterations 500 --output checkpoints/input_dm_cifar10.pt
bash scripts/method.sh --iterations 1500 --warmup-steps 1000 --width 6 \
  --lr 0.0002 --syn-batch 37 \
  --output checkpoints/ddif_cifar10.pt
bash scripts/evaluate.sh \
  --artifact input_dm=checkpoints/input_dm_cifar10.pt \
  --artifact ddif_dm=checkpoints/ddif_cifar10.pt \
  --num-eval 1 --epochs 160
