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

This reaches `method_runs` because the DDiF algorithm executed end to end, but it does not reach `core_claim` because the neural-field artifact underperformed the input-sized baseline.

## Remaining

Run the second compute job. It evaluates a warm-start-only DDiF artifact and a longer reconstruction-regularized DDiF optimization to diagnose whether the previous failure came from weak initialization or DM drift.

## Issues

The first DDiF DM run reduced training loss but produced a lower test accuracy than the input-sized baseline, suggesting that feature matching alone may be moving low-capacity fields away from useful image-like decoded examples.

## Deviations from Paper

The paper evaluates several distillation objectives and large experiment grids. This workspace starts with CIFAR-10 IPC=1 and distribution matching to keep runs within budget. The neural-field representation, coordinate decoding, storage-budget matching, and class-wise feature-matching distillation procedure are preserved.

The second job adds a reconstruction anchor during DM optimization. This is an optimization stabilization change, not a replacement of the neural-field method; the artifact is still produced by coordinate-conditioned fields under the same storage budget.
