# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-01 21:47] - method_runs
- Implemented the DDiF neural-field parameterization and input-sized DM baseline for CIFAR-10.
- Ran the end-to-end method and evaluation pipeline successfully.

### [2026-06-01 21:47] - method_runs
- A clean DDiF run reached 35.22% CIFAR-10 test accuracy versus 25.21% for the input-sized DM baseline.
- Follow-up audit found that the DDiF checkpoint saved only decoded images and the evaluator trusted metadata for the storage budget.
- The evaluator now decodes saved field weights and enforces storage from artifact contents, so the core-claim milestone is pending regeneration and evaluation of a field-backed artifact.

## Stop Justification
- Not stopped. Submitting a regeneration/evaluation job for a field-backed DDiF artifact with enforced budget accounting.
