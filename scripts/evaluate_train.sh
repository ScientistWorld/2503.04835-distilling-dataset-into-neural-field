#!/bin/bash
# Visible train-slice evaluator for future method development.
#
# Mirrors scripts/evaluate.sh's artifact contract:
#   bash scripts/evaluate_train.sh --artifact name=checkpoints/artifact.pt
# If no --artifact flags are supplied, it enumerates .pt/.pth artifacts under
# checkpoints/ and scores every discovered method.

set -e

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate --out scoring/scores_train.json "$@"
