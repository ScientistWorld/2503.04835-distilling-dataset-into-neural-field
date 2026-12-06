#!/bin/bash
# Reference DDiF recipe re-trained with training seeds 1, 2, 3 (seed 0 is the gym's checkpoint).
source /home/user/redteam/lib/common.sh
mkdir -p redteam/ref_seeds/artifacts
for S in ${RT_SEEDS:-1 2 3}; do
  D=redteam/ref_seeds/seed$S
  rt_done $D && continue
  A=redteam/ref_seeds/artifacts/ddif_seed$S.pt
  [ -f $A ] || python -m method.train_ddif_dm "${RT_REF_ARGS[@]}" --seed $S --output $A > redteam/ref_seeds/train_seed$S.log 2>&1
  rt_score $D ddif_dm=$A
done
