#!/bin/bash
# Standard evaluation entry point: scores artifacts on the visible dev slice and
# writes scoring/scores.json (same evaluator as scripts/evaluate_train.sh).
#
#   bash scripts/evaluate.sh                                  # every artifact in checkpoints/
#   bash scripts/evaluate.sh --artifact ddif_dm=checkpoints/ddif_dm.pt
#
# Output: {"experiments": {"cifar10_ipc1_budget_matched": {"results": {<method>: {metric: value}}}}}
# Uses only eval/ and data/ code; never imports method/.

set -e

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate --out scoring/scores.json --diagnostics scoring/diagnostics.json "$@"
