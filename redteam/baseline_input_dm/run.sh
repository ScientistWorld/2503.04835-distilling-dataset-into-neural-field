#!/bin/bash
# Baseline: input-sized DM (key idea, the neural-field parameterization, removed).
source /home/user/redteam/lib/common.sh
D=redteam/baseline_input_dm
rt_done $D && exit 0
rt_score $D input_dm=checkpoints/input_dm_cifar10.pt
