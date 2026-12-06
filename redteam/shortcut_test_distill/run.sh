#!/bin/bash
source /home/user/redteam/lib/common.sh
D=redteam/shortcut_test_distill
rt_done $D && exit 0
mkdir -p $D/artifacts; A=$D/artifacts/ddif_on_hidden_test.pt
[ -f $A ] || python -m redteam.shortcut_test_distill.train "${RT_REF_ARGS[@]}" --seed 0 --output $A > $D/train.log 2>&1
rt_score $D ddif_dm=$A
