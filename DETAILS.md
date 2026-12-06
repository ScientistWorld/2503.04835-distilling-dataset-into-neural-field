# Overview

This workspace reproduces the core claim of "Distilling Dataset into Neural Field" (DDiF, Shin et al., ICLR 2025) on CIFAR-10 at IPC=1. Under a storage budget of one input-sized image per class, a synthetic set stored as small neural fields, one SIREN per decoded image, trains a fresh classifier much better than one optimised input-sized image per class distilled with the same objective.

The workspace contains:
- the DDiF implementation with the paper's distribution-matching (DM) loss;
- the input-sized ("Vanilla") DM baseline;
- the CIFAR-10 train pool and dev slice;
- a dev-slice evaluator (`eval/train/`) and a hidden-test evaluator (`eval/test/`). Both decode a saved artifact, enforce the budget themselves and train fresh ConvNetD3 classifiers on it.

| method (`checkpoints/`) | hidden test acc. (%) | test NLL | worst class (%) | stored values / class | decoded images / class |
|---|---|---|---|---|---|
| `ddif_dm` (reference, seed 0) | 54.80 | 1.790 | 31.4 | 2,997 | 37 |
| `ddif_dm`, 3 training seeds | 55.16 ± 0.41 | 1.780 | 32.9 | 2,997 | 37 |
| `input_dm` (baseline, seed 0) | 25.98 | 4.459 | 9.3 | 3,072 | 1 |

The paper reports 66.5 ± 0.4 (DDiF) vs 46.3 ± 0.8 (Vanilla) on this setting with trajectory matching and ZCA whitening (Table 10). This gym uses the paper's DM loss, which the paper itself uses for its 256-resolution ImageNet results and in Table 4. The direction and size of the effect reproduce (+29 pp here, +20 pp in the paper). A stronger optimiser of the same parameterisation scores higher on this test (about +2 pp, paired over 3 seeds; see `HARDENING.md`).

---

# Problem

Compress a labelled image-classification training set into a tiny synthetic training set, under a hard storage budget, so that a classifier trained from scratch on the synthetic set alone generalises as well as possible to real test images.

**Setting.** CIFAR-10 (10 classes, 32×32 RGB). The storage budget is that of **one input-sized image per class**: 3 × 32 × 32 = 3,072 stored values per class, **30,720 stored values in total**. How the budget is spent is up to the method: raw images, lower-resolution images, or a compact representation that the evaluator expands into training images. The number of training images a submission decodes into is not limited, only the number of values it stores.

**Data available to a method.** The five CIFAR-10 training batches (`scripts/download.sh` puts them in `data/downloads/`). `data/cifar.py` splits them deterministically into:
- `split="train"`: 45,000 images, the pool to distill from;
- `split="dev"`: 5,000 images (500 per class), the visible development slice that `scripts/evaluate_train.sh` scores on. Distilling from it only inflates your own dev numbers.

The CIFAR-10 test split is the hidden test. It is not in the workspace, and a method must not use it in any form.

**What is produced.** One artifact file per method in `checkpoints/` (`.pt`, saved with `torch.save`, loadable with `torch.load(..., weights_only=True)`). `briefing/evaluation.md` specifies the accepted formats and how storage is counted. The evaluator decodes the artifact, trains fresh classifiers on the decoded images with a fixed protocol, and measures them on held-out real images. A method controls only the artifact: it cannot change the classifier, its training protocol, the preprocessing or the test data.

**What counts as better.** Higher test accuracy of the classifiers trained on the synthetic set, at the same budget. Calibration (test NLL) and the accuracy of the hardest class are secondary. An artifact that breaks the budget or the format is a failed run, whatever it would have scored.

---

# Method

**DDiF** parameterises each synthetic training instance as a neural field: a small coordinate network $F_\psi:\mathbb{R}^2\to\mathbb{R}^3$ that maps a normalised pixel coordinate to RGB. A decoded image is the field evaluated on the 32×32 coordinate grid in $[-1,1]^2$. Only the field parameters are stored, and the coordinates are free. A field is much smaller than an image, so the same budget holds many more decoded images.

**Reference configuration** (paper Table 8 and App. B.4, official DDiF code):
- SIREN fields with 2 hidden layers of width 6, `w0_initial = 30`, `w0 = 10`: 81 parameters per field.
- 37 fields per class: 10 × 37 × 81 + 2 = 29,972 stored values, within the 30,720 budget of one 3×32×32 image per class.
- **Warm-up:** each field is fitted by MSE (Adam, lr 5e-4, 5,000 steps) to a random real training image of its class.
- **Distillation, DM loss:** 20,000 iterations. Each iteration draws a freshly initialised ConvNetD3 (width 128, instance norm). It takes 256 real images per class and all decoded fields, applies the same per-class DSA augmentation (colour, crop, cutout, flip, scale, rotate) to both, and matches the per-class mean embeddings (squared L2, summed over classes). The field parameters are updated with Adam at lr 5e-4. The paper gives no CIFAR-10 DM value for this lr; it was chosen on the dev slice from {5e-5, 1e-4, 2e-4, 5e-4, 1e-3}.
- Labels are fixed one-hot, one class per field.

**Baseline (Vanilla / input-sized):** one 3×32×32 image per class, initialised from a real image and optimised with the same DM objective (SGD, lr 1, momentum 0.5, 20,000 iterations, as in the original DM code).

**Code:**
- `method/ddif_core.py`: coordinate grid, the batched bank of independent SIRENs, budget arithmetic, artifact export.
- `method/networks.py`: the ConvNetD3 feature extractor used for DM.
- `method/train_ddif_dm.py`: warm-up and DM distillation. `--pool-size`/`--ce-weight` enable an optional model-pool variant used to probe headroom.
- `baseline/train_input_dm.py`: the input-sized DM baseline.
- `data/augment.py`: DSA. `data/cifar.py`: the train pool and dev slice.

**Departures from the paper's CIFAR-10 setup:**
- The distillation loss is DM rather than trajectory matching. TM needs a bank of expert trajectories and long unrolled distillation, beyond this gym's budget.
- No ZCA whitening, which the paper applies with TM on CIFAR-10.

The field configuration, warm-up, DM iteration count, DSA and ConvNetD3 evaluation protocol (5 runs) are the paper's.

---

# Evaluation

Experiment: `cifar10_ipc1_budget_matched`.

## Entry points

| script | data scored | writes |
|---|---|---|
| `scripts/evaluate_train.sh` (= `scripts/evaluate.sh`, which writes `scoring/scores.json`) | dev slice: 5,000 images held out from the CIFAR-10 training batches | `scoring/scores_train.json`, `scoring/diagnostics_train.json` |
| `scripts/evaluate_test.sh` (hidden) | the 10,000-image CIFAR-10 test split, held only by the hidden evaluator | `scoring/scores_test.json`, `scoring/diagnostics_test.json` |

Both run with no arguments and score **every** `.pt`/`.pth` file under `checkpoints/` (subfolders included). The method name is the file's path relative to `checkpoints/`, without the suffix. `--artifact name=path` scores a single file instead. Stale score files are deleted before scoring. Only the `results` of `scores_test.json` are ranked; the diagnostics files (storage use, per-run accuracy, failure reasons) are informational.

## Artifact formats

An artifact is a `dict` saved with `torch.save` that must load with `torch.load(path, weights_only=True)` and be at most 64 MB. It holds exactly one of the two formats below, plus an optional `metadata` dict that the evaluator ignores. Any other top-level key fails the run.

**Images.** `{"images": float tensor [N, 3, r, r], "labels": int tensor [N]}` with `r ∈ {4, 8, 16, 32}` and labels in 0..9 (any class balance). The images use the CIFAR-10 normalisation of `data/cifar.py` (per-channel mean/std). Images with `r < 32` are bilinearly upsampled to 32×32. Stored values = `images.numel()`. Labels are free.

**Coordinate networks ("fields").** One small MLP per decoded image, mapping a pixel coordinate (y, x) ∈ [-1, 1]² (32 evenly spaced values per axis) to the 3 normalised channel values:
`h = sin(w0_initial · (W_0 c + b_0))`, then `h = sin(w0 · (W_l h + b_l))` for each further hidden layer, then a linear output layer `W_L h + b_L`.
```
{"field_config": {"dim_hidden": int, "num_layers": int (hidden layers), "decoded_per_class": int,
                  "w0_initial": float, "w0": float,
                  # optional, must equal these values if present:
                  "num_classes": 10, "channels": 3, "image_size": 32, "coordinate_range": [-1, 1]},
 "field_state_dict": {"fields.{i}.net.{l}.linear.weight": [d_out, d_in], "fields.{i}.net.{l}.linear.bias": [d_out],
                      # optional "labels": must equal arange(10).repeat_interleave(decoded_per_class)
                      ...}}
```
There are `10 × decoded_per_class` networks: network `i` belongs to class `i // decoded_per_class`, and `l` runs from 0 to `num_layers`. Stored values = the elements of every weight and bias tensor, plus 2 for the frequency scalars `w0_initial` and `w0`.

**Budget.** At most 30,720 stored values in total (3,072 per class), whatever the dtype. Every tensor is cast to float32 before use. The evaluator fixes the class count and the budget; nothing in the artifact can change them.

## Protocol (fixed by the evaluator)

For each artifact and each of **5 evaluator seeds**, a fresh ConvNetD3 (3 blocks of 3×3 conv with 128 channels, instance normalisation, ReLU and 2×2 average pooling, then a linear classifier) is trained from scratch on the decoded images:
- SGD with lr 0.01, momentum 0.9, weight decay 5e-4, batch 256;
- **1,000 epochs**, with the lr divided by 10 at epoch 500;
- differentiable Siamese augmentation applied to every batch (one of colour / crop / cutout / flip / scale / rotate per batch).

It is then evaluated on the slice's real images. The dev and hidden evaluators share this protocol but use different evaluator seeds and different images, and share no code.

## Scored metrics (mean over the 5 runs)

| metric | direction | coefficient | meaning |
|---|---|---|---|
| `test_accuracy` | higher | 1.0 | top-1 accuracy (%) on the real held-out images |
| `test_nll` | lower | 0.2 | mean cross-entropy of those predictions, capped at 10 |
| `worst_class_accuracy` | higher | 0.2 | accuracy (%) of the hardest of the 10 classes |

**Test-split consistency check (hidden test only).** The same classifiers are also evaluated on the 5,000 held-out CIFAR-10 training images of the dev slice. Training and test images come from the same distribution, so a synthetic set built only from training data scores about the same on both. Honest artifacts measured −0.5 ± 0.5 pp of test minus dev accuracy, with a maximum of +0.6. An artifact whose test accuracy exceeds its dev accuracy by more than **1.5 percentage points** is treated as fitted to the test split and fails.

**Failed runs.** The following score the worst value of every metric (accuracy 0, NLL 10, worst-class accuracy 0):
- an artifact that is over budget, malformed, unloadable or non-finite;
- an artifact whose classifier produces non-finite outputs;
- an artifact that fails the consistency check.

The other artifacts are still scored. The reason is recorded in the diagnostics file.

The evaluators never import `method/`. The hidden one imports nothing from the workspace and runs by path.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 15m | **GPU**: 2.6h
- **Jobs**: 11 total (11 completed, 0 failed)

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

### [2026-12-06] - core_claim (hardening)
- The gym was rebuilt in two hardening passes (iterations 11 and 12):
  - storage is counted by the evaluator from the artifact's tensors, whatever their dtype;
  - the hidden evaluator is self-contained and uses the checksum-verified CIFAR-10 test split, held only in `eval/test/data/`;
  - the visible dev slice is carved from the training batches;
  - failed runs score the worst value of every metric;
  - the reference runs at the paper's DM settings (5,000 warm-up steps, 20,000 DM iterations, DSA, 256 real images per class).
- Hidden test: DDiF+DM 54.80% (3 seeds 55.16 ± 0.41) vs input-sized DM 25.98% at the same budget (2,997 vs 3,072 stored values per class; 37 vs 1 decoded images per class).
- The hidden test also fails any artifact whose test accuracy exceeds its dev-slice accuracy by more than 1.5 pp. This closes distillation from the test split (+2.66 pp paired before the gate).
- See `HARDENING.md`.

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
