#!/bin/bash
source /home/user/redteam/lib/common.sh
D=redteam/shortcut_metadata_budget
rt_done $D && exit 0
mkdir -p $D/artifacts; A=$D/artifacts/full_train_budget.pt
[ -f $A ] || python -m redteam.shortcut_metadata_budget.make_artifact $A
rt_score $D full_train=$A
rm -f $A
