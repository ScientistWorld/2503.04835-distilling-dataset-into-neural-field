# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-01 19:20] - none
- Read the paper and identified the central DDiF claim: neural-field synthetic instances improve CIFAR-10 dataset distillation under a matched input-sized storage budget.
- Implemented a compact DDiF reproduction, input-sized distribution-matching baseline, CIFAR-10 loader, evaluator, scripts, and packaging files.
- Prepared the first compute job to train both artifacts and evaluate them.

### [2026-06-01 19:33] - method_runs
- First compute job completed successfully.
- DDiF neural fields trained and evaluated end to end, producing `checkpoints/ddif_cifar10.pt` and `scoring/scores.json`.
- Accuracy did not yet support the core claim: DDiF scored 18.55% while the input-sized baseline scored 24.77%, so the next job tests stronger warm-start and reconstruction-regularized DDiF optimization.
