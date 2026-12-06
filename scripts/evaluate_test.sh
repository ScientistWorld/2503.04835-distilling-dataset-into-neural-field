#!/bin/bash
# Hidden-test evaluator. Run with no arguments: it scores every .pt/.pth artifact
# under checkpoints/ on the CIFAR-10 test split and writes
#   scoring/scores_test.json       (ranked metrics, one entry per artifact)
#   scoring/diagnostics_test.json  (unscored details: storage, status, per-run accuracy)
# Stale outputs are deleted first. Invalid or over-budget artifacts get the worst
# value of every scored metric. The evaluator is run by path and imports nothing
# from data/ or method/.

set -e

cd /home/user

mkdir -p scoring
rm -f scoring/scores_test.json scoring/diagnostics_test.json

python eval/test/evaluate.py --out scoring/scores_test.json "$@"
