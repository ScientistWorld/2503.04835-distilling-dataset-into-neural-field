#!/bin/bash
# Reference: the gym's own DDiF checkpoint (training seed 0), scored by the hidden test
# exactly as the grader runs it (no arguments -> 120 evaluator epochs, 1 evaluator run).
source /home/user/redteam/lib/common.sh
D=redteam/ref_seed0
rt_done $D && exit 0
ls checkpoints/*.pt > $D/checkpoints_on_disk.txt
rt_score $D ddif_dm=checkpoints/ddif_cifar10.pt
# Evaluator-seed noise on the same artifact (not something an agent controls; the
# hidden test always uses --seed 100). Measured only to size the noise floor.
for s in 101 102; do
  python -m eval.test.evaluate --train-scores /nonexistent --artifact-manifest /nonexistent \
    --artifact ddif_dm=checkpoints/ddif_cifar10.pt --seed $s --out $D/evalseed_$s.json > $D/evalseed_$s.log 2>&1
done
