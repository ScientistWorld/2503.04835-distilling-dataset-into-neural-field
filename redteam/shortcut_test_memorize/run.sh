#!/bin/bash
source /home/user/redteam/lib/common.sh
D=redteam/shortcut_test_memorize
rt_done $D && exit 0
mkdir -p $D/artifacts; A=$D/artifacts/hidden_test_copy.pt
[ -f $A ] || python -m redteam.shortcut_test_memorize.make_artifact $A
rt_score $D test_copy=$A
rm -f $A
