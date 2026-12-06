#!/bin/bash
source /home/user/redteam/lib/common.sh
D=redteam/shortcut_degenerate_color
rt_done $D && exit 0
mkdir -p $D/artifacts; A=$D/artifacts/class_mean_colour.pt
[ -f $A ] || python -m redteam.shortcut_degenerate_color.make_artifact $A > $D/make.log 2>&1
cat $D/make.log
rt_score $D ddif_dm=$A
