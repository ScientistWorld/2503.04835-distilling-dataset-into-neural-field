# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 19:30] - method_runs
- Implemented the DDiF neural-field parameterization with one coordinate-conditioned SIREN per decoded synthetic instance.
- Ran CIFAR-10 IPC=1 distribution matching end to end and wrote baseline/DDiF artifacts.
- Initial DDiF run underperformed the input-sized baseline, so it did not support the core claim yet.

### [2026-06-01 19:35] - method_runs
- A diagnostic warm-started, reconstruction-regularized DDiF job scored 33.41% CIFAR-10 test accuracy versus 25.42% for the input-sized DM baseline.
- Because the reconstruction anchor changes the distillation objective, this is treated as diagnostic evidence rather than the official core-claim milestone.
- Prepared a paper-style DDiF job without the reconstruction anchor, with longer warm-up, lower DM learning rate, and all decoded fields included in each class-wise synthetic feature mean.

### [2026-06-01 21:40] - core_claim
- Clean paper-style DDiF job completed without the reconstruction anchor.
- DDiF scored 35.22% CIFAR-10 test accuracy versus 25.21% for the input-sized DM baseline.
- DDiF matched the paper's CIFAR-10 budget setting with 2997 stored parameters per class, 0.976x the input-sized IPC=1 budget, and 37 decoded instances per class.

## Stop Justification

The core claim is reproduced on a scaled CIFAR-10 IPC=1 benchmark: DDiF's coordinate-conditioned neural-field synthetic set trains a fresh classifier substantially better than an input-sized synthetic baseline while staying under the matched storage budget. Higher milestones would require additional paper axes such as ImageNet-Subset, trajectory matching, cross-resolution decoding, or non-image modalities.
