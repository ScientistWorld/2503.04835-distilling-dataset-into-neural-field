# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 21:47] - method_runs
- Implemented the DDiF neural-field parameterization and input-sized DM baseline for CIFAR-10.
- Ran the end-to-end method and evaluation pipeline successfully.

### [2026-06-01 21:47] - core_claim
- Clean paper-style DDiF run reached 35.22% CIFAR-10 test accuracy versus 25.21% for the input-sized DM baseline.
- DDiF stayed within the matched IPC=1 storage budget: 2997 stored parameters per class versus the 3072-parameter input-sized budget.
- Evaluation trained fresh ConvNets from saved artifacts and did not import method code.

## Stop Justification
- Reached `core_claim` on the scaled CIFAR-10 IPC=1 budget-matched experiment.
- Higher milestones would require additional experiment axes such as ImageNet-Subset, trajectory matching, or cross-resolution evaluation.
