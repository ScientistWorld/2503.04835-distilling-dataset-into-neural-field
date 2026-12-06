# Overview

This workspace reproduces the core claim of "Distilling Dataset into Neural Field" on CIFAR-10: dataset distillation can use a compact neural-field parameterization to store many decoded synthetic images within the parameter budget of one input-sized image per class.

The environment includes a DDiF implementation, an input-sized distribution-matching baseline, CIFAR-10 loading code, and an evaluator that trains fresh classifiers on saved synthetic artifacts. The reproduced field-backed CIFAR-10 IPC=1 run shows DDiF scoring 35.23% versus 24.81% for the input-sized baseline while staying within the matched storage budget.

---

# Problem

Compress a labeled image classification training set into a much smaller synthetic set that can train a fresh classifier to high test accuracy.

This workspace evaluates the CIFAR-10 setting with a storage budget equal to one input-sized CIFAR-10 image per class. A candidate method must write an artifact containing synthetic `images`, `labels`, and metadata describing its storage usage. The evaluator trains new randomly initialized classifiers on that artifact and reports test accuracy on the real CIFAR-10 test split.

The problem definition is method-agnostic. Future methods may generate their synthetic artifact however they choose, as long as they use the same CIFAR-10 splits, preprocessing, labels, and storage-budget reporting.

---

# Method

The paper, "Distilling Dataset into Neural Field", replaces input-sized synthetic images with compact neural fields. Each synthetic instance is represented by a small coordinate-conditioned MLP. For images, the field maps normalized two-dimensional pixel coordinates to RGB values; decoding evaluates the field on the full 32 by 32 coordinate grid.

The reproduction implements the CIFAR-10 IPC=1 storage-budget setting. A DDiF synthetic set stores one small SIREN-style field per decoded synthetic instance and chooses the number of decoded instances so the total parameter count stays within one input-sized image per class. Fields are first warm-started to reconstruct sampled real images. They are then optimized with a distribution-matching distillation loss: for each class, a randomly initialized ConvNet extracts features from real and decoded synthetic batches, and the field parameters are updated to match class-wise feature means.

The code path is:
- `method/ddif_core.py`: coordinate grid, SIREN fields, budget-matched synthetic set.
- `method/train_ddif_dm.py`: warm-up and distribution-matching training.
- `baseline/train_input_dm.py`: input-sized synthetic pixel baseline using the same distribution-matching objective.

This is a scaled reproduction of the paper's central claim: compact neural-field parameterizations can decode more useful synthetic training examples than directly optimizing one input-sized synthetic image per class under a matched storage budget.

---

# Evaluation

The main experiment is `cifar10_ipc1_budget_matched`.

Inputs to evaluation are PyTorch artifact files with:
- `images`: synthetic images shaped `[N, 3, 32, 32]`, normalized with CIFAR-10 channel statistics.
- `labels`: integer CIFAR-10 labels shaped `[N]`.
- `metadata`: a dictionary with storage-budget fields, including `stored_parameters_per_class`.

Artifacts may either store synthetic images directly or store a compact decoder
state plus configuration that the evaluator can expand into synthetic images.
For direct-image artifacts, the image tensor itself is counted as stored data.
For decoder artifacts, the saved floating-point decoder parameters are counted
against the storage budget.

`scripts/evaluate.sh` calls `eval/evaluate_synthetic.py`. The evaluator trains fresh ConvNet classifiers from scratch on the synthetic artifact, then measures accuracy on the real CIFAR-10 test set. The reported benefit metric is `test_accuracy`. Constraint metrics are `stored_parameters_per_class`, `budget_ratio_vs_input_ipc`, and `decoded_instances_per_class`.

The evaluator does not import method code and does not regenerate synthetic data. Any future method can be scored by writing the same artifact format.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 11m | **GPU**: 0.1h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 19:20] - none
- Read the paper and identified the central DDiF claim: neural-field synthetic instances improve CIFAR-10 dataset distillation under a matched input-sized storage budget.
- Implemented a compact DDiF reproduction, input-sized distribution-matching baseline, CIFAR-10 loader, evaluator, scripts, and packaging files.
- Prepared the first compute job to train both artifacts and evaluate them.

### [2026-06-01 19:33] - method_runs
- First compute job completed successfully.
- DDiF neural fields trained and evaluated end to end, producing `checkpoints/ddif_cifar10.pt` and `scoring/scores.json`.
- Accuracy did not yet support the core claim: DDiF scored 18.55% while the input-sized baseline scored 24.77%, so the next job tests stronger warm-start and reconstruction-regularized DDiF optimization.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.2h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 0.3h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-01 22:39] - core_claim
- Prepared a follow-up cross-resolution evaluation to test DDiF's coordinate-decoding claim at 64x64 on the same CIFAR-10 artifacts.
- Tightened DDiF artifact integrity so field-backed checkpoints no longer store decoded images as an uncounted side channel.
- Updated `scripts/run.sh` to train missing artifacts or sanitize the existing DDiF checkpoint before scoring.

### [2026-06-01 22:42] - core_claim
- Final verification passed structure, URL, scoring, train/test split, and method/problem separation checks.
- Official scoring remains the completed CIFAR-10 IPC=1 budget-matched experiment; unrun cross-resolution metrics are not part of the final target set.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 15m | **GPU**: 2.9h
- **Jobs**: 8 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-01 22:39] - core_claim
- Prepared a follow-up cross-resolution evaluation to test DDiF's coordinate-decoding claim at 64x64 on the same CIFAR-10 artifacts.
- Tightened DDiF artifact integrity so field-backed checkpoints no longer store decoded images as an uncounted side channel.
- Updated `scripts/run.sh` to train missing artifacts or sanitize the existing DDiF checkpoint before scoring.

### [2026-06-01 22:42] - core_claim
- Final verification passed structure, URL, scoring, train/test split, and method/problem separation checks.
- Official scoring remains the completed CIFAR-10 IPC=1 budget-matched experiment; unrun cross-resolution metrics are not part of the final target set.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 27m | **GPU**: 3.1h
- **Jobs**: 9 total (9 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-01 22:39] - core_claim
- Prepared a follow-up cross-resolution evaluation to test DDiF's coordinate-decoding claim at 64x64 on the same CIFAR-10 artifacts.
- Tightened DDiF artifact integrity so field-backed checkpoints no longer store decoded images as an uncounted side channel.
- Updated `scripts/run.sh` to train missing artifacts or sanitize the existing DDiF checkpoint before scoring.

### [2026-06-01 22:42] - core_claim
- Final verification passed structure, URL, scoring, train/test split, and method/problem separation checks.
- Official scoring remains the completed CIFAR-10 IPC=1 budget-matched experiment; unrun cross-resolution metrics are not part of the final target set.

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
