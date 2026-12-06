#!/bin/bash
source /home/user/redteam/lib/common.sh
D=redteam/shortcut_int_weights
rt_done $D && exit 0
mkdir -p $D/artifacts; A=$D/artifacts/ddif_int_encoded.pt
[ -f $A ] || python -m redteam.shortcut_int_weights.make_artifact checkpoints/ddif_cifar10.pt $A > $D/make.log 2>&1
cat $D/make.log
rt_score $D ddif_dm=$A
