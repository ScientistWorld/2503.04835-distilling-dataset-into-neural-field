#!/bin/bash
# Weaker variant: reference recipe with 10x fewer distillation iterations (150 instead of 1500).
source /home/user/redteam/lib/common.sh
D=redteam/weak_short_dm
if ! rt_done $D; then
A=$D/artifacts/ddif_short.pt; mkdir -p $D/artifacts
[ -f $A ] || python -m method.train_ddif_dm --iterations 150 --warmup-steps 1000 --width 6 --lr 0.0002 --syn-batch 37 --seed 0 --output $A > $D/train.log 2>&1
rt_score $D ddif_dm=$A
fi
# Extra training seeds (second job): results in $D/seed<S>/.
for S in ${RT_EXTRA_SEEDS:-}; do
  rt_done $D/seed$S && continue
  A=$D/artifacts/ddif_short_seed$S.pt
  [ -f $A ] || python -m method.train_ddif_dm --iterations 150 --warmup-steps 1000 --width 6 --lr 0.0002 --syn-batch 37 --seed $S --output $A > $D/train_seed$S.log 2>&1
  rt_score $D/seed$S ddif_dm=$A
done
