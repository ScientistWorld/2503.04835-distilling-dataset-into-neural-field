#!/bin/bash
# Reproduce the paper's results end-to-end (reference configuration, training seed 0).
#
# Runs inside the compute container (GPU), working directory /home/user, after
# scripts/download.sh has fetched CIFAR-10. Steps:
#   1. input-sized DM baseline  -> checkpoints/input_dm.pt   (~5 min on one GPU)
#   2. DDiF (SIREN fields) + DM -> checkpoints/ddif_dm.pt    (~6 min on one GPU)
#   3. dev-slice scores         -> scoring/scores.json, scoring/scores_train.json
#   4. hidden-test scores       -> scoring/scores_test.json  (only where eval/test/ is present)
#
# Expected (hidden test, mean of 5 evaluator runs): DDiF ~55% (3 training seeds:
# 55.16 +- 0.41), input-sized baseline ~26% (25.99 +- 0.33).

set -e

cd /home/user

bash scripts/baseline.sh --seed 0 --output checkpoints/input_dm.pt
bash scripts/method.sh --seed 0 --output checkpoints/ddif_dm.pt
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
if [ -f eval/test/evaluate.py ]; then
  bash scripts/evaluate_test.sh
fi
