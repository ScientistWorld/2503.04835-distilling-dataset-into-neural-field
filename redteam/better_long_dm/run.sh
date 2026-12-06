#!/bin/bash
# Better variant (more training): 5000 distillation iterations (vs 1500) and a 256-image
# real batch per class (vs 64) for a less noisy feature-mean target. Same budget, same fields.
source /home/user/redteam/lib/common.sh
D=redteam/better_long_dm
rt_done $D && exit 0
A=$D/artifacts/ddif_long.pt; mkdir -p $D/artifacts
[ -f $A ] || python -m method.train_ddif_dm --iterations 5000 --real-batch 256 --warmup-steps 1000 --width 6 --lr 0.0002 --syn-batch 37 --seed 0 --output $A > $D/train.log 2>&1
rt_score $D ddif_dm=$A
