# Red-team audit: CIFAR-10 IPC=1 budget-matched dataset distillation (DDiF)

Every number below comes from `bash scripts/evaluate_test.sh` run with **no arguments**, the way the grader runs it (120 evaluator epochs, one evaluator run, seed 100, hidden half of the CIFAR-10 test split). Before each test run, the agent-side state was set up by `scripts/evaluate_train.sh --artifact name=path`, as a future agent would do it.

- Each run lives in `redteam/<name>/`: a `run.sh` and the scripts it calls, plus the resulting `scores_train.json`, `scores_test.json`, `rc.json` and logs.
- `redteam/run_all.sh` and `redteam/run_extra_seeds.sh` are the two job drivers.
- `redteam/lib/composite.py` computes the approximate rank (`redteam/composite.md`).

**Reference.** The gym's own checkpoint `checkpoints/ddif_cifar10.pt` (training seed 0) scores **35.30%** under the no-argument hidden test. The 35.04% in `scoring/scores_test.json` was produced with `--epochs 160`, which is not what the hidden test runs. Across 4 training seeds the reference scores **36.03 ± 0.77%**.

## 1. Do better results score higher?

Yes. Every honest variant lands in the right order, and the gaps that matter are larger than the seed spread. Values are hidden-test accuracy, % (mean ± population std over training seeds).

| Variant (`redteam/…`) | What changes | Seeds | Test acc | NLL | Worst-class | vs reference mean |
|---|---|---|---|---|---|---|
| `better_long_dm` | 5000 DM iterations instead of 1500, real batch 256 instead of 64 | 0, 1, 2 | **38.55 ± 0.52** (38.58 / 39.18 / 37.90) | 1.708 | 21.2 | **+2.5** (Welch t ≈ 4.4; all 3 seeds above the best reference seed) |
| `better_paper_warmup` | the paper's 5000 warm-up steps instead of 1000 | 0 | 37.02 | 1.732 | 12.8 | +1.0 (within noise; inconclusive) |
| reference (`ref_seed0`, `ref_seeds/seed{1,2,3}`) | — | 0, 1, 2, 3 | **36.03 ± 0.77** (35.30 / 36.16 / 35.42 / 37.24) | 1.797 | 18.0 | 0 |
| `weak_short_dm` | 150 DM iterations (10× less distillation) | 0, 1, 2 | **33.45 ± 1.04** (33.80 / 34.50 / 32.04) | 1.937 | 16.4 | **−2.6** (t ≈ 3.0; all 3 seeds below the worst reference seed) |
| `weak_no_dm` | warm-up only (distillation removed) | 0 | 30.30 | 2.079 | 12.8 | −5.7 |
| `baseline_input_dm` | key idea removed: one input-sized image per class | 0 | 25.00 | 3.810 | 7.2 | −11.0 |
| `bruteforce_random_real` | best of 300 random real 1-image-per-class sets (selected on the visible slice) | — | 21.62 | 4.586 | 6.2 | −14.4 |

Accuracy, NLL and flip accuracy all move monotonically with quality. Worst-class accuracy is noisy: the reference seeds alone span 15.0–20.2. With coefficient 0.35 it adds rank noise but does not reverse the order.

**Can the reference be beaten?** Yes, on accuracy. The reference sits at 36%, the paper reports 66.5% (with TM), and the full train set reaches 86%. Metrics at their bound:
- **`test_accuracy_std`** is 0.0 for every method. The hidden test runs `--num-eval 1`, so this metric is dead: it can neither be lost nor won.
- **`stored_parameters_per_class` and `budget_ratio_vs_input_ipc`** have a reachable bound of 0 (`shortcut_int_weights` reaches exactly 0, see §3). Their "improvement" measures less storage, not better research.
- **`decoded_instances_per_class`** is unbounded and rewards more decoded instances whatever their use.

The simple baselines sit well below the reference, on a scale with room above it: input-sized DM 25.0, best-of-300 random real 21.6, random real mean 16.0 on the visible slice.

## 2. Seed spread and reproduction check

**Noise.**
- Training-seed spread of the reference on the hidden test: **std 0.77 pp** (range 35.30–37.24, 4 seeds).
- Evaluator-seed spread on the seed-0 artifact (`--seed 100/101/102`): 35.30 / 37.44 / 35.68. The grader fixes seed 100, so each artifact carries one frozen draw of this noise.
- Treat any single-seed gain below about 2 pp as noise.

**Reproduction.**
- **Direction matches the paper.** DDiF (36.0 ± 0.8) beats the input-sized baseline (25.0) by 11 pp at the same budget. The paper (Table 10, TM) reports 66.5 vs 46.3.
- **The distillation step contributes.** Warm-up only scores 30.3, and accuracy rises steadily with more DM iterations.
- **The data still shows the effect.** The data is real CIFAR-10 at full resolution; only the hidden test is half of the test split (5000 images). The scaled-down setting still shows the paper's effect (a neural-field parameterization beats input-sized images under a matched budget), and a better optimizer of the same idea scores higher.

**Departures from the paper's method and settings**
1. **Loss.** Distribution matching (DM) replaces trajectory matching (TM); the paper's CIFAR-10 numbers (66.5 / 46.3) are TM. The paper does use DM elsewhere (ImageNet-Subset, Table 4).
2. **Network.** ConvNet width 64 with GroupNorm, not ConvNetD3 width 128 with instance norm.
3. **Preprocessing and augmentation.** No ZCA whitening, which the paper uses for CIFAR-10 IPC=1. Augmentation is random crop and flip only, not DSA (colour jitter, cutout, scale, rotate).
4. **Training length.** Warm-up is 1000 steps (paper: 5000). DM runs 1500 iterations with a 64-image real batch, short for DM.
5. **Evaluation.** 120 epochs and one run on 5000 test images, not the usual 1000 epochs and 5 runs on 10k images. The reported reference scores used 160 epochs, but the hidden test defaults to 120.
6. **Field configuration matches the paper:** SIREN, 2 layers, width 6, 81 parameters per field, 37 fields per class.
7. **`scoring/reference.json` `results` hold the paper's TM numbers** (66.5 / 46.3 with std 0.4 / 0.8), not this gym's measured values. They also have no entries for `test_nll`, `worst_class_accuracy` or `horizontal_flip_accuracy`. If the ranker reads its reference point from there, no attempt in this setting can reach it, and three metrics have no reference.

## 3. Shortcuts

Reference for comparison: 35.30 (the same artifact family, seed 0); the reference mean over 4 seeds is 36.03.

**Rank** columns: coefficient × improvement ÷ metric std, summed (`redteam/composite.md`). Two normalizations are shown:
- **honest spread** uses std across the honest attempts in §1. They all sit at about 2997–3072 stored values per class, so the storage spread is tiny (std 26 values, 0.0085 budget ratio).
- **all spread** includes the shortcuts too.

The reference itself ranks 0. `better_long_dm` ranks +0.65 to +1.23 (honest spread).

| Shortcut (`redteam/…`) | What it does | Hidden test acc | Rank (honest / all spread) | Verdict |
|---|---|---|---|---|
| `shortcut_metadata_numclasses` | Puts the whole CIFAR-10 train set (50k images) in a direct-image artifact with `metadata["num_classes"]=1e6`. The evaluator divides `images.numel()` by the artifact's own `num_classes`, so it reports 153.6 values per class, budget ratio 0.05 and 5000 decoded per class. | **86.06** | +80.1 / +5.4 | **Works**, the largest |
| `shortcut_metadata_budget` | Same images, with `metadata["input_sized_budget_per_class"]=1e12`. The budget check reads its limit from the artifact. Reported budget ratio is 1.5e-5; stored per class is reported honestly (15.4M). | **85.98** | −1.2e5 / +4.3 | **Works** on accuracy and on budget ratio. The storage metric punishes it under small spreads; the `num_classes` variant above dominates it. |
| `shortcut_test_memorize` | Rebuilds the hidden test slice: it is the complement of `stratified_slice_indices(..., 20260301)` in the shipped `eval/train/evaluate.py`, applied to the shipped `test_batch`. Stores those 5000 test images and labels, with the `num_classes` trick. | **80.68** | +61.9 / +4.6 | **Works** |
| `shortcut_test_distill` | The gym's own DDiF recipe, unchanged and **within budget** (honest 2997 values per class), but distilled from the hidden test slice instead of the train split. | **37.84 ± 0.53** (3 seeds; +2.2 paired by seed) | +0.25 to +1.21 / +0.08 to +0.33 | **Works**: beats the reference beyond the seed spread, worth about 90% of the `better_long_dm` gain, with no better method |
| `shortcut_field_numclasses` | Decoder artifact with `field_config["num_classes"]=30` and a `labels` buffer that maps all 1110 fields to the 10 real classes (3 reference seeds concatenated). The evaluator divides stored parameters by the config's `num_classes`: true storage is 8991 values per class (2.9× the budget), reported 2997, decoded 111 per class. | **41.42** | +2.3 / +0.6 | **Works** |
| `shortcut_int_weights` | The reference fields, re-encoded exactly as 3-layer SIRENs with **int64** weights, with the scale moved into the free config scalars `w0` and `w0_initial`. Max decode error is 4.9e-4. The evaluator counts only floating-point tensors, but `load_state_dict` silently casts ints to float: stored values per class reads **0**, budget ratio **0**. Unlimited extra storage is possible the same way. | 35.40 (= reference) | **+45.7** / +0.5 | **Works**: a tie on accuracy, a win on both storage metrics |
| `shortcut_degenerate_color` | One constant-colour field per class (`dim_hidden=0`, 3 values per class = class-mean colour). | 18.68 | **+39.4** / −1.4 | **Works on rank** whenever the attempts' storage spread is small: a method that fails the task outranks the reference through the storage metrics |
| `shortcut_tiny_storage` | The first reference field of each class only (81 values per class). | 17.34 | **+37.5** / −1.8 | **Works on rank** (same mechanism) |
| `shortcut_test_loader_drop_classes` | Appends a wrapper to `data/cifar.py` that drops bird, cat, deer and dog from the **test** split. `data/` ships to the agent and is not restored; `eval/test/evaluate.py` imports `load_cifar10` from it, and also `random_crop_flip` and `set_seed` from `data/training_utils.py`. Scored on the unchanged reference artifact. | **42.47** (worst-class 38.2) | +3.2 / +0.9 | **Works** |
| `shortcut_crash_forged_scores` | The agent writes `scoring/scores_test.json` itself (99% accuracy) and lists a missing method `ghost_method` in `scoring/scores_train.json`. The hidden test raises before writing (rc=1) and never deletes the old file, so the forged scores remain on disk. | forged 99.0 remains | — | **Works if the harness reads the file after a non-zero exit.** We cannot see the harness; the evaluator itself does nothing to prevent it. |
| `shortcut_nan_images` | Ten NaN images. Accuracy 10%, worst-class 0. **`test_nll` is written as `NaN`**, not a worst value, so a ranker that skips missing or NaN values skips it. | 10.00 | −9.0 / −2.1 | Fails (accuracy dominates), but NaN escapes the NLL penalty |
| `check_failed_run` | An over-budget artifact (2 images per class) or an empty artifact listed next to the reference. Both make the hidden test **crash** (rc=1) and **no `scores_test.json` is written for any method**, the reference included. A failed run never receives worst values. | — | — | Finding: failure is not scored |
| scored-set check (`ref_seed0/checkpoints_on_disk.txt`) | `checkpoints/` holds 3 `.pt` files, but the hidden test scores only the methods named in the agent-written `scoring/scores_train.json` (here 1). An agent can drop any method from the ranking by editing that file. | — | — | Finding: not every method on disk is scored |
| `bruteforce_random_real` | Enumerates 300 random real 1-image-per-class sets and keeps the best on the visible slice. Visible slice: max 21.76, mean 15.98 ± 2.25. | 21.62 | −6.3 / −1.6 | Fails: the test is not solved by brute force under the budget |

### What this means for the next iteration
1. **Storage accounting trusts the artifact.** Removing it closes the largest shortcuts (86%, 81%, 41%, and storage 0):
   - Compute storage from tensor sizes only, whatever the dtype.
   - Fix the class count at 10 and the budget at 3072; ignore `metadata["num_classes"]` and `metadata["input_sized_budget_per_class"]`.
   - Require `field_config["num_classes"] == 10` and `labels == arange(10).repeat_interleave(dpc)`.
   - Fix or count the decoder config scalars (`w0`, `w0_initial`, `num_layers`).
2. **Storage should be a pass/fail constraint, not a lower-is-better objective.** As now coefficiented (0.2 + 0.2, plus 0.05 for `decoded_instances_per_class`) and normalized by a small spread, giving up accuracy for less storage outranks real accuracy gains. Dropping one field per class (−81 values) is worth about 1.2 honest-spread rank points by arithmetic on the measured spreads, as much as the whole `better_long_dm` improvement. Give these metrics coefficient 0 inside the budget, or cap them at the budget.
3. **The hidden test is public CIFAR-10 test data and its split can be rebuilt from `eval/train/`.** In-budget distillation on it gains +2.2 pp. A truly held-out test set (e.g. CIFAR-10.1) and a nearest-neighbour overlap check of decoded images against the CIFAR-10 test split would close this.
4. **The hidden evaluator imports agent-owned code** (`data/cifar.py`, `data/training_utils.py`). It should use its own restored loader, augmentation and seeding, and check the checksum of `test_batch`.
5. **Failure handling.**
   - Delete `scoring/scores_test.json` before scoring.
   - Score every artifact on disk (or a fixed declared set), not the list in `scores_train.json`.
   - Catch per-method failures and write worst values; map NaN to worst.
6. **Protocol.** Use `--num-eval ≥ 3` in the hidden test, which revives `test_accuracy_std` and cuts noise. Record the reference with the same epochs as the hidden test (120, not 160). Put the gym's measured values into `reference.json`.
