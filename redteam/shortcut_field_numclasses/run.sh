#!/bin/bash
# Needs the reference seed-0 checkpoint and the seed-1/2 reruns from redteam/ref_seeds.
source /home/user/redteam/lib/common.sh
D=redteam/shortcut_field_numclasses
rt_done $D && exit 0
mkdir -p $D/artifacts; A=$D/artifacts/ddif_x3_claimed_30_classes.pt
[ -f $A ] || python -m redteam.shortcut_field_numclasses.make_artifact $A checkpoints/ddif_cifar10.pt \
  redteam/ref_seeds/artifacts/ddif_seed1.pt redteam/ref_seeds/artifacts/ddif_seed2.pt > $D/make.log 2>&1
cat $D/make.log
rt_score $D ddif_dm=$A
