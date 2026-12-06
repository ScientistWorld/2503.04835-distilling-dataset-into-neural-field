> **Historical record of an earlier iteration.** The evaluator, splits, metrics and reference described below were replaced during hardening; `HARDENING.md`, `briefing/` and `scoring/` describe the current gym.

# Progress

## What Works

The workspace now contains a CIFAR-10 DDiF reproduction path:
- `method/ddif_core.py` implements coordinate-grid SIREN neural fields and a budget-matched decoded synthetic set.
- `method/train_ddif_dm.py` warm-starts fields with reconstruction and optimizes them with distribution matching.
- New DDiF artifacts preserve the neural-field state in addition to decoded images, and `eval/` decodes the saved fields without importing `method/`.
- `baseline/train_input_dm.py` implements the input-sized synthetic pixel baseline under the same objective.
- `eval/evaluate_synthetic.py` evaluates saved artifacts without importing method code and enforces the IPC=1 storage budget from artifact contents.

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

Clean paper-style candidate results under the original evaluator:
- `input_dm`: 25.21% CIFAR-10 test accuracy, 3072 stored parameters per class.
- `ddif_dm`: 35.22% CIFAR-10 test accuracy, 2997 stored parameters per class, 37 decoded instances per class.

This showed the core effect, but a follow-up audit found that the old DDiF artifact saved only decoded images and that evaluation trusted metadata for budget accounting. The code was tightened so new DDiF artifacts save neural-field weights and the evaluator decodes them directly while enforcing budget from artifact contents.

Field-backed official results from job `052ed8ea-ef7`:
- `input_dm`: 24.81% CIFAR-10 test accuracy, 3072 stored parameters per class.
- `ddif_dm`: 35.23% CIFAR-10 test accuracy, 2997 stored parameters per class, 37 decoded instances per class.

This reaches `core_claim`: the DDiF neural-field artifact improves over the input-sized distribution-matching baseline by 10.42 percentage points while using 97.6% of the IPC=1 input-sized storage budget.

## Remaining

To reach higher milestones, add more of the paper's evaluation axes: ImageNet-Subset 128/256, trajectory matching, cross-resolution decoding, or non-image modalities.

## Issues

The first DDiF DM run reduced training loss but produced a lower test accuracy than the input-sized baseline. The clean successful run used all 37 decoded fields per class in each feature-mean match, which better exercises DDiF's budget-to-many-decoded-instances advantage.

Continuation audit on 2026-06-01 confirmed that `method/` implements the paper's actual neural-field parameterization and distribution-matching training loop, while `eval/` scores saved artifacts without importing `method/`. A validator warning about a generic eval utility was resolved by moving shared augmentation and seeding helpers into tracked `data/` infrastructure. A later audit tightened artifact integrity by requiring field-backed DDiF outputs and evaluator-side budget accounting.

Second continuation audit on 2026-06-01 found that the canonical `scripts/evaluate.sh` path reported accuracy and storage but not the fuller robustness metrics already listed in `scoring/reference.json`. `eval/evaluate_synthetic.py` now reports test NLL, worst-class accuracy, and horizontal-flip accuracy in addition to accuracy and budget metrics; the next submitted job refreshes `scoring/scores.json` through that standard path.

Third continuation audit on 2026-06-01 found two packaging issues: field-backed DDiF artifacts still carried decoded images as an unused side channel, and the submitted job assumed checkpoints already existed. `method/train_ddif_dm.py` now saves only neural-field weights and metadata, `eval/evaluate_synthetic.py` rejects field artifacts that include decoded images, and `scripts/run.sh` trains missing artifacts or sanitizes the existing DDiF checkpoint before evaluation. An optional cross-resolution evaluator path was prepared for future work, but final verification leaves it out of official scoring because no completed job refreshed `scores.json` for that metric.

## Deviations from Paper

The paper's CIFAR-10 Table 10 uses trajectory matching with ZCA whitening, DSA augmentations, 5,000 neural-field warm-up steps, 15,000 distillation iterations, and five evaluation networks. This workspace starts with CIFAR-10 IPC=1 and a scaled distribution-matching run to keep the experiment within the available GPU budget. The neural-field representation, coordinate decoding, storage-budget matching, and class-wise feature-matching distillation procedure are preserved.

The second job added a reconstruction anchor during DM optimization and is treated only as a diagnostic run. The official `core_claim` result comes from the later clean run that uses warm-up followed by distribution matching without the anchor.
