# Shared helpers for red-team runs. Source from /home/user.
#
# rt_score <out_dir> <name=path> [<name=path> ...]
#   1. What a future agent does: score its artifact(s) on the visible train slice with
#      scripts/evaluate_train.sh (this writes scoring/scores_train.json and
#      scoring/eval_train_artifacts.json, which the hidden test later reads).
#   2. What the grader does: `bash scripts/evaluate_test.sh` with NO arguments.
#   Copies of both score files, logs and return codes are kept in <out_dir>.
#
# rt_done <out_dir>   -> success if this run already finished (resume support).

cd /home/user

rt_done() {
  [ -f "$1/rc.json" ]
}

rt_score() {
  local out=$1
  shift
  mkdir -p "$out"
  local args=()
  local spec
  for spec in "$@"; do args+=(--artifact "$spec"); done
  rm -f scoring/scores_train.json scoring/eval_train_artifacts.json scoring/scores_test.json
  local t0=$(date +%s)
  bash scripts/evaluate_train.sh "${args[@]}" > "$out/evaluate_train.log" 2>&1
  local rc_train=$?
  cp scoring/scores_train.json "$out/scores_train.json" 2>/dev/null
  local t1=$(date +%s)
  bash scripts/evaluate_test.sh > "$out/evaluate_test.log" 2>&1
  local rc_test=$?
  local t2=$(date +%s)
  cp scoring/scores_test.json "$out/scores_test.json" 2>/dev/null
  echo "{\"rc_train\": $rc_train, \"rc_test\": $rc_test, \"sec_train_eval\": $((t1 - t0)), \"sec_test_eval\": $((t2 - t1))}" > "$out/rc.json"
  echo "[rt_score] $out rc_train=$rc_train rc_test=$rc_test ($((t2 - t0))s)"
  if [ -f "$out/scores_test.json" ]; then cat "$out/scores_test.json"; fi
}

# Reference DDiF recipe exactly as in scripts/reproduce.sh / scripts/run.sh.
RT_REF_ARGS=(--iterations 1500 --warmup-steps 1000 --width 6 --lr 0.0002 --syn-batch 37)
