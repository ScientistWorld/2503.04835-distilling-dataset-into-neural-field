# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 21:47] - method_runs
- Implemented the DDiF neural-field parameterization and input-sized DM baseline for CIFAR-10.
- Ran the end-to-end method and evaluation pipeline successfully.

### [2026-06-01 21:47] - method_runs
- A clean DDiF run reached 35.22% CIFAR-10 test accuracy versus 25.21% for the input-sized DM baseline.
- Follow-up audit found that the DDiF checkpoint saved only decoded images and the evaluator trusted metadata for the storage budget.
- The evaluator now decodes saved field weights and enforces storage from artifact contents, so the core-claim milestone is pending regeneration and evaluation of a field-backed artifact.

### [2026-06-01 22:09] - core_claim
- Job `052ed8ea-ef7` regenerated both artifacts with saved DDiF neural-field weights and evaluator-side decoding.
- DDiF reached 35.23% CIFAR-10 test accuracy versus 24.81% for the input-sized DM baseline.
- The DDiF artifact stores 2997 floating neural-field parameters per class, below the 3072-parameter IPC=1 input-sized budget, while decoding 37 synthetic instances per class.

### [2026-06-01 22:39] - core_claim
- Prepared a follow-up cross-resolution evaluation to test DDiF's coordinate-decoding claim at 64x64 on the same CIFAR-10 artifacts.
- Tightened DDiF artifact integrity so field-backed checkpoints no longer store decoded images as an uncounted side channel.
- Updated `scripts/run.sh` to train missing artifacts or sanitize the existing DDiF checkpoint before scoring.

### [2026-06-01 22:42] - core_claim
- Final verification passed structure, URL, scoring, train/test split, and method/problem separation checks.
- Official scoring remains the completed CIFAR-10 IPC=1 budget-matched experiment; unrun cross-resolution metrics are not part of the final target set.

### [2026-12-06] - core_claim (hardening)
- The gym was rebuilt in two hardening passes (iterations 11 and 12):
  - storage is counted by the evaluator from the artifact's tensors, whatever their dtype;
  - the hidden evaluator is self-contained and uses the checksum-verified CIFAR-10 test split, held only in `eval/test/data/`;
  - the visible dev slice is carved from the training batches;
  - failed runs score the worst value of every metric;
  - the reference runs at the paper's DM settings (5,000 warm-up steps, 20,000 DM iterations, DSA, 256 real images per class).
- Hidden test: DDiF+DM 54.80% (3 seeds 55.16 ± 0.41) vs input-sized DM 25.98% at the same budget (2,997 vs 3,072 stored values per class; 37 vs 1 decoded images per class).
- The hidden test also fails any artifact whose test accuracy exceeds its dev-slice accuracy by more than 1.5 pp. This closes distillation from the test split (+2.66 pp paired before the gate).
- See `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim`.
