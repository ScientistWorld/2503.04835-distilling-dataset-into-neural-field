# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-01 19:30] - method_runs
- Implemented the DDiF neural-field parameterization with one coordinate-conditioned SIREN per decoded synthetic instance.
- Ran CIFAR-10 IPC=1 distribution matching end to end and wrote baseline/DDiF artifacts.
- Initial DDiF run underperformed the input-sized baseline, so it did not support the core claim yet.

### [2026-06-01 19:35] - method_runs
- A diagnostic warm-started, reconstruction-regularized DDiF job scored 33.41% CIFAR-10 test accuracy versus 25.42% for the input-sized DM baseline.
- Because the reconstruction anchor changes the distillation objective, this is treated as diagnostic evidence rather than the official core-claim milestone.
- Prepared a paper-style DDiF job without the reconstruction anchor, with longer warm-up, lower DM learning rate, and all decoded fields included in each class-wise synthetic feature mean.

## Stop Justification
