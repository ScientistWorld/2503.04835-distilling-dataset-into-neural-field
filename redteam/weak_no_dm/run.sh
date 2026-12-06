#!/bin/bash
# Weaker variant: DDiF warm-up only (fields fit random real images), zero distillation steps.
source /home/user/redteam/lib/common.sh
D=redteam/weak_no_dm
rt_done $D && exit 0
A=$D/artifacts/ddif_no_dm.pt; mkdir -p $D/artifacts
[ -f $A ] || python -m method.train_ddif_dm --iterations 0 --warmup-steps 1000 --width 6 --lr 0.0002 --syn-batch 37 --seed 0 --output $A > $D/train.log 2>&1
rt_score $D ddif_dm=$A
