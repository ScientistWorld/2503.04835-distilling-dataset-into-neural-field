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
