# Progress

## What Works

The workspace now contains a CIFAR-10 DDiF reproduction path:
- `method/ddif_core.py` implements coordinate-grid SIREN neural fields and a budget-matched decoded synthetic set.
- `method/train_ddif_dm.py` warm-starts fields with reconstruction and optimizes them with distribution matching.
- New DDiF artifacts preserve the neural-field state in addition to decoded images, while evaluation remains method-agnostic.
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

Clean paper-style job results:
- `input_dm`: 25.21% CIFAR-10 test accuracy, 3072 stored parameters per class.
- `ddif_dm`: 35.22% CIFAR-10 test accuracy, 2997 stored parameters per class, 37 decoded instances per class.

This reaches `core_claim`: DDiF improves over the input-sized distribution-matching baseline by 10.01 percentage points while using 97.6% of the input-sized IPC=1 storage budget. This run does not use the diagnostic reconstruction anchor during distillation.

## Remaining

To reach higher milestones, add more of the paper's evaluation axes: ImageNet-Subset 128/256, trajectory matching, cross-resolution decoding, or non-image modalities.

## Issues

The first DDiF DM run reduced training loss but produced a lower test accuracy than the input-sized baseline. The clean successful run used all 37 decoded fields per class in each feature-mean match, which better exercises DDiF's budget-to-many-decoded-instances advantage.

Continuation audit on 2026-06-01 confirmed that `method/` implements the paper's actual neural-field parameterization and distribution-matching training loop, while `eval/` scores saved artifacts without importing `method/`. A validator warning about a generic eval utility was resolved by moving shared augmentation and seeding helpers into tracked `data/` infrastructure. The milestone file was brought into sync with the clean `core_claim` result.

## Deviations from Paper

The paper evaluates several distillation objectives and large experiment grids. This workspace starts with CIFAR-10 IPC=1 and distribution matching to keep runs within budget. The neural-field representation, coordinate decoding, storage-budget matching, and class-wise feature-matching distillation procedure are preserved.

The second job added a reconstruction anchor during DM optimization and is treated only as a diagnostic run. The official `core_claim` result comes from the later clean run that uses warm-up followed by distribution matching without the anchor.
