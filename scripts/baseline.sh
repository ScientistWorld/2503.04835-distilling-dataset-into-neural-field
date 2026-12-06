#!/bin/bash
# Train the input-sized ("Vanilla") distribution-matching baseline: one optimised
# 3x32x32 image per class under the same objective and budget.
#
#   bash scripts/baseline.sh --seed 0 --output checkpoints/input_dm.pt

set -e

cd /home/user

python -m baseline.train_input_dm "$@"
