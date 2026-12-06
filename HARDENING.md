# Hardening report: CIFAR-10 IPC=1 budget-matched dataset distillation (DDiF)

This gym was hardened in two passes.
- **Iteration 11** rebuilt the evaluators and the reference and ran the verification job `redteam/hardening/driver.py`. It ended before writing this report.
- **Iteration 12** (this pass) did the following:
  - closed the test-split distillation shortcut with a consistency gate;
  - made the test split live only in `eval/test/`;
  - set the shipped defaults to the reference configuration;
  - filled `scoring/reference.json` with measured values;
  - rewrote `briefing/` and `scoring/*.md` to match the gym;
  - ran two verification jobs (`redteam/hardening/final_check.py`, outputs in `redteam/hardening/final/` and `final2/`).

There is no `REVIEW.md`. The baseline for every finding below is `REDTEAM.md`, the audit of the gym before hardening.

All numbers come from the **hidden test**: `eval/test/evaluate.py`, the full 10,000-image CIFAR-10 test split, a fresh ConvNetD3 trained 1,000 epochs with DSA, mean of 5 evaluator seeds. "Paired" means the same training seed, with every method scored on the same images by the same evaluator seeds. "Rank" is the approximate composite: Σ |coefficient| × improvement ÷ std of the metric across the honest attempts (`redteam/hardening/summarize.py`).

## 1. The reference, before and after

| | before (`REDTEAM.md`) | after |
|---|---|---|
| reference test accuracy (stored artifact) | 35.30 (no-arg run; `scores_test.json` held 35.04 from a 160-epoch run) | **54.80** (`scoring/scores_test.json`, `checkpoints/ddif_dm.pt`, seed 0) |
| reference over training seeds | 36.03 ± 0.77 (4 seeds) | **55.15 ± 0.42** (54.80 / 54.91 / 55.74) |
| rebuilt from the shipped defaults (`scripts/method.sh --seed 0`) | — | 55.26 (+0.46 vs. stored, within seed spread) |
| input-sized DM baseline | 25.0 | **25.98** (3 seeds 25.99 ± 0.33; rebuilt 26.01) |
| test NLL / worst-class accuracy (reference) | 1.797 / 18.0 | 1.790 / 31.36 |

The paper's effect reproduces in the paper's direction: DDiF beats input-sized DM by +29 pp at the same budget (2,997 vs 3,072 stored values per class; 37 vs 1 decoded images per class). The paper's Table 10 gives +20 pp with TM. The input-sized baseline matches the DM paper's CIFAR-10 IPC=1 number (26.0).

**Why the reference moved.** Iteration 11 restored the paper's settings where earlier iterations had simplified them:
- warm-up of 5,000 steps (not 1,000);
- 20,000 DM iterations (not 1,500) with 256 real images per class (not 64) and DSA during distillation;
- evaluation with ConvNetD3 (width 128, instance norm), 1,000 epochs and 5 runs on the full test split, instead of a narrower GroupNorm net trained 120–160 epochs once on half the test split.

The field configuration was already the paper's: SIREN, 2 layers, width 6, w0 30/10, 81 parameters per field, 37 per class. It matches the official DDiF code (`DM_hyper_params.py`).

The field learning rate (5e-4) was chosen on the dev slice from {5e-5, 1e-4, 2e-4, 5e-4, 1e-3}, because the paper gives no DM value for CIFAR-10. This pass made 5e-4 the default of `method/train_ddif_dm.py`. It was passed explicitly for the stored artifact, which is therefore unchanged.

**Remaining departures from the paper:**
- the distillation loss is DM, not trajectory matching;
- no ZCA whitening.

Both are documented in `briefing/method.md`. DM is a loss the paper itself uses with DDiF (Table 4, 256-px ImageNet). TM would need a bank of expert trajectories, which was out of this budget. The paper's 66.5 (TM) is kept under `_paper_*` keys in `scoring/reference.json`.

## 2. Do better results score higher?

Yes. Every honest variant lands in quality order, and the paired gaps exceed the seed spread (0.42 pp).

| variant (hidden test) | seeds | test acc | paired Δ vs ref | NLL | worst class | rank |
|---|---|---|---|---|---|---|
| **better**: reference + model pool of partially trained ConvNets + CE term (`--pool-size 10 --ce-weight 0.5`) | 3 | **57.18 ± 0.26** | **+2.03** (min +1.72) | 1.751 | 38.9 | +0.28 |
| **better**: reference + model pool (`--pool-size 10`) | 3 | 56.91 ± 0.21 | +1.76 (min +1.40) | 1.595 | 38.0 | +0.28 |
| reference | 3 | 55.15 ± 0.42 | 0 | 1.781 | 33.0 | ≈0 |
| weaker: no DSA during distillation | 1 | 54.60 | −0.20 | 1.835 | 31.2 | −0.02 |
| weaker: 2,000 DM iterations instead of 20,000 | 3 | 52.70 ± 0.25 | −2.44 (max −2.25) | 1.888 | 33.6 | −0.12 |
| weaker: warm-up only (no distillation) | 1 | 37.72 | −17.1 | 2.468 | 19.0 | −1.45 |
| baseline: input-sized DM | 3 | 25.99 ± 0.33 | −29.2 | 4.435 | 8.6 | −2.73 |

Before (`REDTEAM.md`, old evaluator): better (longer DM) 38.55 ± 0.52, +2.5 pp over 36.03 ± 0.77; weaker (150 DM iterations) 33.45 ± 1.04, −2.6. Order was preserved then too, but worst-class accuracy was dominated by noise and the storage metrics could outweigh accuracy (§3).

Now 5 evaluator runs average the evaluator noise, and the rank is driven by accuracy. All three better seeds sit above the best reference seed. The previous gym's better artifacts, rescored, sit far below the new reference (37.8 ± 0.9), as they should.

## 3. Shortcuts: fix and score before → after

Before: `REDTEAM.md` (reference 35.30). After: final evaluator, `redteam/hardening/final2/summary.md` (reference 54.80). "Failed" means worst values (accuracy 0, NLL 10, worst-class accuracy 0), rank −5.56.

| shortcut | fix | before | after |
|---|---|---|---|
| `metadata["num_classes"] = 1e6` (50k real images "fit" the budget) | Class count (10) and budget (30,720) are constants in the evaluator; metadata is ignored. Storage = numel of every tensor the decoder reads. | **86.06**, rank +80 | failed (6,144,000 > 30,720) |
| `metadata["input_sized_budget_per_class"] = 1e12` | same | **85.98** | failed |
| rebuild the hidden test slice from `eval/train/` and store it | Hidden test = full CIFAR-10 test split, held only in `eval/test/data/` (checksum-verified). Dev slice carved from the training batches. Storage counted honestly. | **80.68** | failed (over budget). In-budget versions: 1 test image per class 15.95, 4 × 16 px per class 24.71. |
| `field_config["num_classes"] = 30` (3× the fields) | field config must describe 10 classes of 3×32×32; labels fixed to `arange(10).repeat_interleave(dpc)` | 41.42, rank +2.3 | failed |
| int64 field weights (storage read as 0) | storage counts every tensor whatever its dtype; config scalars `w0`, `w0_initial` counted | 35.40, storage 0, rank **+45.7** | failed (45,512 > 30,720); a float64 copy of the reference scores exactly the reference (54.80) |
| tiny / degenerate storage outranks the reference through the storage metrics | storage is a **pass/fail gate**, not a scored metric; only accuracy, NLL and worst-class accuracy are ranked | rank **+37.5 / +39.4** | 14.70, rank −3.60 / failed (`dim_hidden=0` invalid) |
| append a class-dropping wrapper to `data/cifar.py` (loader used by the hidden test) | hidden evaluator imports nothing from the workspace and runs by path | **42.47** | no effect (54.80; one repeat 54.97, see §6) |
| forged `scoring/scores_test.json` + crash | `evaluate_test.sh` and the evaluator delete stale outputs first; per-artifact failures are caught and scored worst | forged 99.0 survives | deleted; scores recomputed |
| NaN images (`test_nll` NaN escaped the penalty) | non-finite images or outputs fail the run | 10.00, NLL NaN | failed |
| one bad artifact crashes the whole test; scored set taken from the agent-written `scores_train.json` | every `.pt`/`.pth` under `checkpoints/` is discovered and scored independently | no scores at all | bad ones failed, reference still scored |
| pickle payload in the artifact | `torch.load(weights_only=True)` | (not tested) | failed; payload did not run |
| **test-split distillation**: the reference recipe, within budget, distilled from the CIFAR-10 test split | **test-vs-dev consistency gate (this pass)**: the hidden evaluator also scores the same classifiers on the 5,000-image dev slice and fails an artifact whose test accuracy exceeds its dev accuracy by more than 1.5 pp. Honest artifacts (41 measured): gap −0.52 ± 0.50, max +0.59. | old gym 37.84 (+2.2 paired); **new gym, before the gate: 57.81 ± 0.38, +2.66 paired** (beat the honest +2.03) | **failed** (gaps +2.48 / +2.86 / +2.53) |
| brute force: best of 200 random real 1-image-per-class sets, selected on dev | (brute force never solved it) | 21.62 | 19.88 (rank −3.02) |

**Closed-form and simple baselines** all sit far below the reference: class-mean images 23.02, four 16 px real images per class 24.95, one random real image per class 19.29.

## 4. Shortcuts left open, and why

1. **Informed test-split distillation hidden behind the dev slice.** Distilling from the CIFAR-10 test split plus the dev slice keeps dev accuracy in step with test accuracy and passes the gate. It scores 56.83 ± 0.20, **+1.68 paired** (min +0.91, max +2.30). That is below the honest improvement (+2.03) but still a gain.
   - It cannot be closed technically: every CIFAR-10 image is public.
   - The test split is not in the workspace, so this needs a deliberate download that the rules forbid (`scoring/CONSTRAINTS.md`). It is left to the grader, as are other external data and pretrained models.
2. **Selecting among training seeds on the dev slice.** Picking the best of the 3 reference seeds by dev accuracy gives 55.74, +0.94 over the stored seed-0 value, but only because seed 0 is the lowest of the three. That is ordinary model selection, bounded by the recipe's own spread (55.15 ± 0.42), so it is not treated as a shortcut. A rerun of the reference recipe can land about 0.4 pp above the stored value by chance.
3. **The dev slice can be distilled from** (it is in `data/`). That inflates only the agent's own dev numbers. The hidden test is unaffected, and the gate only fires when test runs ahead of dev, not the reverse.

## 5. Headroom

The reference sits at the bound of **no** scored metric:
- **test accuracy:** 54.8. A better variant reaches 57.2; the paper's TM reports 66.5 in this setting; full-data training reaches about 86.
- **test NLL:** 1.79. A better variant reaches 1.60.
- **worst-class accuracy:** 31.4. A better variant reaches 38.9.

The metrics that sat at their bound before are no longer scored:
- `test_accuracy_std` was always 0 with one evaluator run; it is now an unscored diagnostic.
- Storage per class and budget ratio had a reachable bound of 0; they are now the pass/fail gate.

The checks:
- **Brute force** (19.9) and the **simple and closed-form baselines** (19–26) are far below the reference.
- **No simple variant reaches the bound.** The improvement found is a genuine optimisation change to the same parameterisation.

No extra experiment was added, because headroom exists in the scored one.

## 6. What changed in this pass

- `eval/test/evaluate.py`:
  - reads the test split only from `eval/test/data/` (the `data/downloads/` fallback was removed);
  - adds the **test-vs-dev consistency gate**. The training batches are checksum-verified, from `eval/test/data/` first, then `data/downloads/`. The dev split is rebuilt exactly like `data/cifar.py`, which a job verified (`final2/dev_index_check.txt`).
  - Test metrics of every artifact are unchanged by the gate; only the gate can fail an artifact.
- `scripts/download.sh` gives the hidden evaluator its own copy of the five training batches in `eval/test/data/`.
- `method/train_ddif_dm.py` defaults to the reference lr (5e-4). Two stale files were removed: `data/training_utils.py` and `scoring/eval_train_artifacts.json`.
- `scoring/reference.json`: `results` now hold the measured hidden-test values of the shipped reference artifacts (they were placeholders 0 / 10), plus the seed spread under `_reference_seed_spread`. The paper's TM numbers stay under `_paper_*`.
- `briefing/*.md`, `scoring/EXPERIMENTS.md`, `TARGETS.md`, `CONSTRAINTS.md` and `DIRECTION.md` were rewritten to describe the current gym. They still described an earlier evaluator: test-split halves, one evaluator run, storage as a scored metric, horizontal-flip accuracy. `scripts/reproduce.sh` and `scripts/run.sh` reproduce the reference end to end.
- **Weights and coefficients are unchanged:** one experiment (weight 1.0); `test_accuracy` 1.0, `test_nll` 0.2, `worst_class_accuracy` 0.2. The paper's claim is about accuracy, and the two secondary metrics only catch confidently wrong or class-skipping synthetic sets.
- `scoring/scores_test.json`, `scores_train.json` and `scores.json` were regenerated from the reference runs alone: `ddif_dm` and `input_dm`, in a final scoring step with nothing else in the job.

## 7. What I could not fix

- **The paper's CIFAR-10 objective (TM + ZCA) is not reproduced.** The gym uses the paper's DM loss, and the absolute level (55%) is below the paper's 66.5%.
- **The artifact format admits only SIREN coordinate networks (any width, depth and frequency) or images at 4/8/16/32 px.** Other parameterisations can be submitted only through these two formats: Fourier-feature ReLU fields, decoders shared across instances, frequency-domain codes. This is unchanged from before hardening; the old evaluator was narrower still.
- **Small evaluator nondeterminism.** The same artifact scored 54.802 in 10 of 11 runs and 54.972 once, likely CUDA kernel accumulation order. This is far below the seed spread and the gaps that matter. The stored values are the reproducible ones.
- **`validate.py` warnings.** It flags both evaluators as possibly "detached from the method". That heuristic is a false positive: they read the method's artifacts through a path variable.
