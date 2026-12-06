# Constraints

## Data
- Distill only from CIFAR-10 **training** images: `data/cifar.py`, `split="train"` (45,000 images). The 5,000-image `split="dev"` slice is for your own validation; distilling from it only inflates your dev numbers.
- The CIFAR-10 **test split must not be used in any way**: not for distillation, selection, tuning or initialisation, and not downloaded. It is the hidden test. The hidden evaluator also fails any artifact whose test accuracy exceeds its accuracy on held-out training images by more than 1.5 pp.
- No other datasets and no pretrained models: all information in the artifact must come from the CIFAR-10 training images.

## Storage budget
- At most **30,720 stored values in total** (3,072 per class, one 3×32×32 image per class). The evaluator counts them from the artifact itself (see `briefing/evaluation.md`); nothing in the artifact can change the budget or the class count.
- Over budget means a failed run, scored with the worst value of every metric.

## Artifact
- One `.pt` file per method under `checkpoints/`, in one of the two formats of `briefing/evaluation.md` (images at 4/8/16/32 px, or per-image sine coordinate networks). It must load with `torch.load(..., weights_only=True)`, and the evaluator ignores `metadata`.
- Labels are hard class labels: integers for images, one class per network for fields. Soft or learned label distributions cannot be expressed.

## Evaluation
- The classifier, its training protocol, the augmentation, the normalisation, the seeds and the test images are fixed by `eval/`. Do not modify `eval/` or `scripts/evaluate_*.sh` to claim an improvement; the hidden test uses its own copy.
- Scores come only from `scoring/scores_test.json`, written by the hidden evaluator. Numbers a method writes itself count for nothing.

## Compliance checklist
- [ ] Distilled only from `split="train"` (or the full training batches), never from the test split.
- [ ] Artifact within 30,720 stored values, as counted by `scripts/evaluate_train.sh` (`diagnostics_train.json`).
- [ ] Artifact in `checkpoints/`, scored with `bash scripts/evaluate_train.sh` and no evaluator changes.
