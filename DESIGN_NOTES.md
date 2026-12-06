> **Historical record of an earlier iteration.** The evaluator, splits, metrics and reference described below were replaced during hardening; `HARDENING.md`, `briefing/` and `scoring/` describe the current gym.

# Design Notes

## Checks

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; train invokes `eval.train.evaluate` and writes `scoring/scores_train.json`, while test invokes `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults; both slices enumerate artifacts or accept explicit `--artifact method=path` entries.
- Checked train/test leakage with grep; there are no cross-imports between `eval/train/` and `eval/test/`. The test slice only reads the train score file and artifact manifest to preserve method identity across slices.
- Checked that evaluation reads saved artifacts instead of regenerating the method inline. Both slices load `.pt`/`.pth` artifacts and train fresh evaluator classifiers from the decoded synthetic set.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stub exists.
- Ran `bash -n` on both train/test wrapper scripts.

## Changes

- Added three anti-shortcut metrics to both train and test evaluators:
  - `test_nll`, to penalize classifiers that reach accuracy through brittle or overconfident predictions.
  - `worst_class_accuracy`, to expose artifacts that improve aggregate accuracy by neglecting hard classes.
  - `horizontal_flip_accuracy`, to test simple label-preserving robustness using the same trained evaluator classifier.
- Updated `scoring/reference.json` so every metric entry has `higher_is_better`, `coefficient`, and `description`.
- Kept the split style as stratified halves of the CIFAR-10 test set. This is appropriate here because the paper's core claim is dataset-distillation utility under a storage budget, and the held-out half should detect methods tuned to visible evaluation examples while preserving comparable difficulty.

## Runtime Concerns For Runner Iteration

- I did not run evaluators or produce numbers in this edit-only pass. The runner should verify that `test_nll`, `worst_class_accuracy`, and `horizontal_flip_accuracy` are present in both `scores_train.json` and `scores_test.json`.
- The train/test split has 5,000 CIFAR-10 test images per slice, stratified by class. This should be large enough to avoid obvious saturation, but the runner should watch whether `worst_class_accuracy` is noisy when `--num-eval` remains at 1.
- `horizontal_flip_accuracy` assumes CIFAR-10 horizontal flips preserve labels, consistent with the existing evaluator's training augmentation. If this metric behaves unexpectedly for specific classes, prefer lowering its coefficient rather than removing the coverage signal.
- The broader `scripts/evaluate.sh` path was intentionally left unchanged because this iteration was scoped to train/test design files. The new metrics are computed by `eval/train/` and `eval/test/`; a later maintenance pass may choose to mirror them in the legacy all-test evaluator for consistency.
