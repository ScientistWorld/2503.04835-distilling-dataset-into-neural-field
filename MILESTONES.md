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

## Stop Justification
- Stopping at `core_claim`: the stricter field-backed artifact supports the central claim on the scaled CIFAR-10 IPC=1 distribution-matching reproduction. Higher milestones would require additional paper axes such as trajectory matching, ImageNet subsets, cross-resolution decoding, or non-image modalities.
