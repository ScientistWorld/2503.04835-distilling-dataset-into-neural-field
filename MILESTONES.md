# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 19:50] - method_runs
- Implemented DDiF as one coordinate-conditioned SIREN neural field per synthetic instance.
- Ran the DDiF and input-sized distribution-matching pipelines end to end on CIFAR-10 IPC=1.

### [2026-06-01 21:41] - core_claim
- Completed a clean paper-style DDiF run without the diagnostic reconstruction anchor during distillation.
- Reproduced the core claim on CIFAR-10 IPC=1: DDiF reached 35.22% test accuracy versus 25.21% for the input-sized DM baseline.
- DDiF used 2997 stored parameters per class, staying within the 3072-parameter input-sized IPC=1 budget while decoding 37 instances per class.

### [2026-06-01 22:05] - core_claim
- Audited the continuation workspace and restored `core_claim`.
- Confirmed that evaluation reads saved artifacts independently of `method/`.
- Moved shared training utilities from `eval/` to `data/` so validation reports clean import separation and artifact-reading checks.

## Stop Justification
- Completed at milestone `core_claim`.
