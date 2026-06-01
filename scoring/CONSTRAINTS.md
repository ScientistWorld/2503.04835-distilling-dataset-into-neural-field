# Constraints

## Data

Use the CIFAR-10 train and test splits loaded by `data/cifar.py`. The test split must not be used for method training, validation, or synthetic data optimization.

## Storage Budget

For `cifar10_ipc1_budget_matched`, the storage budget is one input-sized CIFAR-10 image per class: `3 * 32 * 32 = 3072` scalar values per class. A method may decode more synthetic examples, but the reported stored parameter count per class must not exceed this budget for a valid comparison.

## Evaluation

Evaluation must train fresh classifiers from scratch on the submitted synthetic artifact through `scripts/evaluate.sh`. Do not change the CIFAR-10 preprocessing, classifier family, train/test split, or metric definitions when claiming an improvement on this benchmark.

For cross-resolution metrics, use the same stored artifact and the same CIFAR-10 split. Neural-field methods may only change the deterministic coordinate grid used for decoding; input-sized artifacts must be resized with the evaluator's interpolation path. Do not store a separate 64x64 artifact for the cross-resolution target.

## Compliance Checklist

- [ ] Uses only the provided CIFAR-10 train split for method training.
- [ ] Does not use CIFAR-10 test labels outside evaluation.
- [ ] Reports stored parameters per class.
- [ ] Keeps `stored_parameters_per_class <= 3072` for the main experiment.
- [ ] Uses the same stored artifact for normal and cross-resolution scoring.
- [ ] Scores artifacts through `scripts/evaluate.sh`.
