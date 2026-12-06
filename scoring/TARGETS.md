# Evaluation Targets

## cifar10_ipc1_budget_matched

Scored (the `results` of `scoring/scores_test.json`; coefficients from `scoring/reference.json`):

| metric | direction | coefficient | reference (hidden test) | input-sized baseline |
|---|---|---|---|---|
| `test_accuracy` (%) | higher is better | 1.0 | 54.80 | 25.98 |
| `test_nll` | lower is better | 0.2 | 1.790 | 4.459 |
| `worst_class_accuracy` (%) | higher is better | 0.2 | 31.36 | 9.32 |

- **Benefit:** `test_accuracy`, the accuracy of fresh ConvNetD3 classifiers trained only on the decoded synthetic set and tested on the real CIFAR-10 test split. It is the mean of 5 evaluator runs.
- **Coverage and calibration:** `test_nll` and `worst_class_accuracy` (same runs).
- **Constraints (pass/fail gates):**
  - storage of at most 3,072 values per class (30,720 in total), counted by the evaluator from the artifact's tensors in any dtype;
  - on the hidden test, test accuracy may not exceed the same classifiers' accuracy on the held-out dev images by more than 1.5 pp (the test-split consistency check).

  An artifact that fails either gate, or is malformed, unloadable or non-finite, is a failed run and gets accuracy 0, NLL 10 and worst-class accuracy 0.

Unscored, in `scoring/diagnostics_test.json`: stored values per class, decoded images per class, per-run accuracies and their standard deviation, dev accuracy, the test − dev gap, and failure reasons.

Run `bash scripts/evaluate_train.sh` (dev slice) to score every artifact in `checkpoints/`. The hidden test runs `bash scripts/evaluate_test.sh` with no arguments.
