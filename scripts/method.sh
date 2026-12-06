#!/bin/bash
# Train the paper's method (DDiF neural fields + distribution matching) and write a
# field artifact. Defaults are the reference configuration; see method/train_ddif_dm.py.
#
#   bash scripts/method.sh --seed 0 --output checkpoints/ddif_dm.pt

set -e

cd /home/user

python -m method.train_ddif_dm "$@"
