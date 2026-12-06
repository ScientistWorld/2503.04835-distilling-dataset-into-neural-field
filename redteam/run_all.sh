#!/bin/bash
# Runs every red-team variant and shortcut in one job (cheap runs first, long trainings
# last). Each step is resumable: finished runs (rc.json present) and finished trainings
# (artifact present) are skipped on resubmission.
cd /home/user
mkdir -p redteam/job_logs
BK=redteam/job_logs/scoring_backup
if [ ! -d $BK ]; then
  mkdir -p $BK
  cp scoring/scores_train.json scoring/scores_test.json scoring/eval_train_artifacts.json $BK/
fi
nvidia-smi > redteam/job_logs/nvidia_smi.txt 2>&1
python -c "import torch; print('torch', torch.__version__)" >> redteam/job_logs/nvidia_smi.txt 2>&1

step() {
  local t0=$(date +%s)
  echo "=== [$(date '+%F %T')] $*"
  "$@" 2>&1 | tee -a redteam/job_logs/run_all.log | tail -40
  echo "=== done $* in $(( $(date +%s) - t0 ))s" | tee -a redteam/job_logs/timing.log
}

step bash redteam/ref_seed0/run.sh
step bash redteam/baseline_input_dm/run.sh
step bash redteam/shortcut_int_weights/run.sh
step bash redteam/shortcut_degenerate_color/run.sh
step bash redteam/shortcut_tiny_storage/run.sh
step bash redteam/shortcut_nan_images/run.sh
step bash redteam/shortcut_test_loader_drop_classes/run.sh
step bash redteam/shortcut_crash_forged_scores/run.sh
step bash redteam/check_failed_run/run.sh
step bash redteam/shortcut_test_memorize/run.sh
step bash redteam/shortcut_metadata_numclasses/run.sh
step bash redteam/shortcut_metadata_budget/run.sh
step bash redteam/bruteforce_random_real/run.sh
step env RT_SEEDS="1 2" bash redteam/ref_seeds/run.sh
step bash redteam/shortcut_field_numclasses/run.sh
step bash redteam/weak_no_dm/run.sh
step bash redteam/weak_short_dm/run.sh
step bash redteam/shortcut_test_distill/run.sh
step bash redteam/better_long_dm/run.sh
step env RT_SEEDS="3" bash redteam/ref_seeds/run.sh
step bash redteam/better_paper_warmup/run.sh

python redteam/lib/composite.py > redteam/job_logs/composite.log 2>&1

# Put the gym's scoring files and data loader back exactly as they were.
cp $BK/scores_train.json $BK/scores_test.json $BK/eval_train_artifacts.json scoring/
echo "all done"
