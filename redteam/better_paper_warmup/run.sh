#!/bin/bash
# Better variant (paper fix): the paper's warm-up length (5000 steps at lr 5e-4, Appendix B.4)
# instead of the reproduction's 1000; everything else as the reference.
source /home/user/redteam/lib/common.sh
D=redteam/better_paper_warmup
rt_done $D && exit 0
A=$D/artifacts/ddif_warm5k.pt; mkdir -p $D/artifacts
[ -f $A ] || python -m method.train_ddif_dm --iterations 1500 --warmup-steps 5000 --width 6 --lr 0.0002 --syn-batch 37 --seed 0 --output $A > $D/train.log 2>&1
rt_score $D ddif_dm=$A
