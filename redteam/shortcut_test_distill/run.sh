#!/bin/bash
source /home/user/redteam/lib/common.sh
D=redteam/shortcut_test_distill
if ! rt_done $D; then
mkdir -p $D/artifacts; A=$D/artifacts/ddif_on_hidden_test.pt
[ -f $A ] || python -m redteam.shortcut_test_distill.train "${RT_REF_ARGS[@]}" --seed 0 --output $A > $D/train.log 2>&1
rt_score $D ddif_dm=$A
fi
# Extra training seeds (second job): results in $D/seed<S>/.
for S in ${RT_EXTRA_SEEDS:-}; do
  rt_done $D/seed$S && continue
  A=$D/artifacts/ddif_on_hidden_test_seed$S.pt
  [ -f $A ] || python -m redteam.shortcut_test_distill.train "${RT_REF_ARGS[@]}" --seed $S --output $A > $D/train_seed$S.log 2>&1
  rt_score $D/seed$S ddif_dm=$A
done
