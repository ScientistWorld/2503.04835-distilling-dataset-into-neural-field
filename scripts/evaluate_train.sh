#!/bin/bash
# Visible dev-slice evaluator (5,000 images held out from the CIFAR-10 training
# batches). Same artifact contract, storage accounting and classifier protocol as
# the hidden test. With no arguments it scores every .pt/.pth under checkpoints/;
#   bash scripts/evaluate_train.sh --artifact my_method=path/to/artifact.pt
# scores a single artifact. Writes scoring/scores_train.json and
# scoring/diagnostics_train.json.

set -e

cd /home/user

mkdir -p scoring
rm -f scoring/scores_train.json scoring/diagnostics_train.json

python -m eval.train.evaluate --out scoring/scores_train.json "$@"
