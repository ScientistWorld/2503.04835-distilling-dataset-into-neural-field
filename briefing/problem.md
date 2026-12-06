# Problem

Compress a labelled image-classification training set into a tiny synthetic training set, under a hard storage budget, so that a classifier trained from scratch on the synthetic set alone generalises as well as possible to real test images.

**Setting.** CIFAR-10 (10 classes, 32×32 RGB). The storage budget is that of **one input-sized image per class**: 3 × 32 × 32 = 3,072 stored values per class, **30,720 stored values in total**. How the budget is spent is up to the method: raw images, lower-resolution images, or a compact representation that the evaluator expands into training images. The number of training images a submission decodes into is not limited, only the number of values it stores.

**Data available to a method.** The five CIFAR-10 training batches (`scripts/download.sh` puts them in `data/downloads/`). `data/cifar.py` splits them deterministically into:
- `split="train"`: 45,000 images, the pool to distill from;
- `split="dev"`: 5,000 images (500 per class), the visible development slice that `scripts/evaluate_train.sh` scores on. Distilling from it only inflates your own dev numbers.

The CIFAR-10 test split is the hidden test. It is not in the workspace, and a method must not use it in any form.

**What is produced.** One artifact file per method in `checkpoints/` (`.pt`, saved with `torch.save`, loadable with `torch.load(..., weights_only=True)`). `briefing/evaluation.md` specifies the accepted formats and how storage is counted. The evaluator decodes the artifact, trains fresh classifiers on the decoded images with a fixed protocol, and measures them on held-out real images. A method controls only the artifact: it cannot change the classifier, its training protocol, the preprocessing or the test data.

**What counts as better.** Higher test accuracy of the classifiers trained on the synthetic set, at the same budget. Calibration (test NLL) and the accuracy of the hardest class are secondary. An artifact that breaks the budget or the format is a failed run, whatever it would have scored.
