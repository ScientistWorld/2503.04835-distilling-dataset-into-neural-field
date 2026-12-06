#!/bin/bash
# Second job: two more training seeds for the variants whose gap to the reference is
# within ~3 seed standard deviations (better_long_dm, weak_short_dm, shortcut_test_distill).
cd /home/user
BK=redteam/job_logs/scoring_backup
step() {
  local t0=$(date +%s)
  echo "=== [$(date '+%F %T')] $*"
  "$@" 2>&1 | tee -a redteam/job_logs/run_extra_seeds.log | tail -30
  echo "=== done $* in $(( $(date +%s) - t0 ))s" | tee -a redteam/job_logs/timing.log
}
step env RT_EXTRA_SEEDS="1 2" bash redteam/weak_short_dm/run.sh
step env RT_EXTRA_SEEDS="1 2" bash redteam/shortcut_test_distill/run.sh
step env RT_EXTRA_SEEDS="1 2" bash redteam/better_long_dm/run.sh
python redteam/lib/composite.py > redteam/job_logs/composite.log 2>&1
cp $BK/scores_train.json $BK/scores_test.json $BK/eval_train_artifacts.json scoring/
echo "all done"
