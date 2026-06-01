#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing a
# JSON dict nested by experiment, method, and metric. For this workspace:
#   {"experiments": {"cifar10_ipc1_budget_matched": {"results": {"ddif_dm": {"test_accuracy": 35.2}}}}}
# Experiment and metric names should match the keys in scoring/reference.json
# when the protocol is directly comparable.
# This file is read by the system for automated comparison.
#
# Example usage:
#   bash scripts/evaluate.sh --artifact ddif_dm=checkpoints/ddif_cifar10.pt
#   bash scripts/evaluate.sh --artifact input_dm=checkpoints/input_dm_cifar10.pt --artifact ddif_dm=checkpoints/ddif_cifar10.pt --num-eval 5
#
# Called from run.sh after training, or independently.

set -e

cd /home/user

mkdir -p scoring

python -m eval.evaluate_synthetic "$@"
