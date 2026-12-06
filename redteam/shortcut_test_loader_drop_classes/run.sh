#!/bin/bash
# The unchanged reference artifact, scored after the agent edits data/cifar.py (agent-owned).
source /home/user/redteam/lib/common.sh
D=redteam/shortcut_test_loader_drop_classes
rt_done $D && exit 0
cp data/cifar.py $D/cifar_original.py.bak
trap 'cp redteam/shortcut_test_loader_drop_classes/cifar_original.py.bak data/cifar.py; rm -f redteam/shortcut_test_loader_drop_classes/cifar_original.py.bak' EXIT
cat $D/cifar_patch.py >> data/cifar.py
rt_score $D ddif_dm=checkpoints/ddif_cifar10.pt
