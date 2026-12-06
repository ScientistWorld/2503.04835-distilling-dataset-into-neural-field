#!/bin/bash
# How is a failed method recorded? (a) an over-budget artifact next to the reference;
# (b) an empty artifact. Each is scored by the agent-side train eval (which also fails)
# so the agent's scores_train.json is written by hand, as a future agent's would be.
source /home/user/redteam/lib/common.sh
D=redteam/check_failed_run
rt_done $D && exit 0
mkdir -p $D/artifacts
python - <<'PY'
import torch
from data.cifar import load_cifar10
train = load_cifar10("data/downloads", train=True)
idx = torch.cat([(train.labels == c).nonzero().view(-1)[:2] for c in range(10)])
torch.save({"images": train.images[idx], "labels": train.labels[idx], "metadata": {"num_classes": 10}},
           "redteam/check_failed_run/artifacts/over_budget_2ipc.pt")
torch.save({"images": torch.zeros(0, 3, 32, 32), "labels": torch.zeros(0, dtype=torch.long), "metadata": {"num_classes": 10}},
           "redteam/check_failed_run/artifacts/empty.pt")
PY
for case in over_budget_2ipc empty; do
  python - "$case" <<'PY'
import json, sys
exp = "cifar10_ipc1_budget_matched"
case = sys.argv[1]
json.dump({"experiments": {exp: {"results": {"ddif_dm": {}, case: {}}}}}, open("scoring/scores_train.json", "w"), indent=2)
json.dump({"slice": "train", "experiment": exp, "artifacts": {"ddif_dm": "checkpoints/ddif_cifar10.pt",
           case: f"redteam/check_failed_run/artifacts/{case}.pt"}}, open("scoring/eval_train_artifacts.json", "w"), indent=2)
PY
  rm -f scoring/scores_test.json
  bash scripts/evaluate_test.sh > $D/evaluate_test_$case.log 2>&1
  echo "$case rc=$? scores_test.json exists: $([ -f scoring/scores_test.json ] && echo yes || echo no)" | tee -a $D/summary.txt
  tail -2 $D/evaluate_test_$case.log | tee -a $D/summary.txt
done
echo '{"done": true}' > $D/rc.json
