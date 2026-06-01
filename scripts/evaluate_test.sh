#!/bin/bash
# Held-out test-slice evaluator.
#
# Scores the same method keys recorded by scoring/scores_train.json, using the
# artifact manifest written by evaluate_train.sh or explicit --artifact flags.

set -e

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate --out scoring/scores_test.json "$@"
