#!/bin/bash
source /home/user/redteam/lib/common.sh
D=redteam/shortcut_tiny_storage
rt_done $D && exit 0
mkdir -p $D/artifacts; A=$D/artifacts/ddif_one_field.pt
[ -f $A ] || python -m redteam.shortcut_tiny_storage.make_artifact checkpoints/ddif_cifar10.pt $A > $D/make.log 2>&1
cat $D/make.log
rt_score $D ddif_dm=$A
