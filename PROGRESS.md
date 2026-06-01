# Progress

## What Works

The workspace now contains a CIFAR-10 DDiF reproduction path:
- `method/ddif_core.py` implements coordinate-grid SIREN neural fields and a budget-matched decoded synthetic set.
- `method/train_ddif_dm.py` warm-starts fields with reconstruction and optimizes them with distribution matching.
- `baseline/train_input_dm.py` implements the input-sized synthetic pixel baseline under the same objective.
- `eval/evaluate_synthetic.py` evaluates saved artifacts without importing method code.

## Results

First job results:
- `input_dm`: 24.77% CIFAR-10 test accuracy.
- `ddif_dm`: 18.55% CIFAR-10 test accuracy.

This reached `method_runs` because the DDiF algorithm executed end to end, but it did not reach `core_claim` because the neural-field artifact underperformed the input-sized baseline.

Second job results:
- `input_dm`: 25.42% CIFAR-10 test accuracy, 3072 stored parameters per class.
- `ddif_warmup`: 25.56% CIFAR-10 test accuracy, 2952 stored parameters per class. This diagnostic artifact is not included in official scoring.
- `ddif_dm`: 33.41% CIFAR-10 test accuracy, 2952 stored parameters per class.

The second job demonstrates that the neural-field representation can beat the input-sized baseline under the budget, but it used a reconstruction anchor during DM optimization. Because that anchor is an extra objective term beyond the paper-style DDiF training loop, the official milestone remains `method_runs` until a clean DDiF run without the anchor supports the claim.

## Remaining

The next submitted job runs paper-style DDiF without the reconstruction anchor, using width 6, 1000 warm-up steps, 1500 DM iterations at a lower learning rate, and all 37 decoded fields per class in each synthetic feature mean.

## Issues

The first DDiF DM run reduced training loss but produced a lower test accuracy than the input-sized baseline. Warm-starting plus a reconstruction anchor stabilized the low-capacity neural fields, but the clean claim still needs to be verified without that extra term.

## Deviations from Paper

The paper evaluates several distillation objectives and large experiment grids. This workspace starts with CIFAR-10 IPC=1 and distribution matching to keep runs within budget. The neural-field representation, coordinate decoding, storage-budget matching, and class-wise feature-matching distillation procedure are preserved.

The second job adds a reconstruction anchor during DM optimization. This is an optimization stabilization change, not a replacement of the neural-field method; the artifact is still produced by coordinate-conditioned fields under the same storage budget.
