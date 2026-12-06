# Research Direction

## Research problem
Dataset distillation under a strict storage budget: produce a stored representation, no larger than one CIFAR-10 image per class, whose decoded images train a fresh classifier as well as possible.

## In scope
- How the budget is spent: the number, resolution and size of decoded instances; the architecture, frequencies and depth of the coordinate networks; low-resolution image sets.
- How the stored values are optimised: distillation objectives (distribution, gradient or trajectory matching, and others), initialisation, augmentation during distillation, optimisers and schedules, feature-extractor pools, and longer or better-tuned training.
- Using the dev slice for model selection and diagnosis.

The reference sits at about 55% on the hidden test. The paper's stronger trajectory-matching objective reports 66.5% in this setting, so there is substantial room above it.

## Out of bounds
- Any use of the CIFAR-10 test split, other datasets or pretrained networks.
- Exceeding the budget, or hiding information outside the counted tensors.
- Changing the evaluator, the classifier, its training protocol or the preprocessing.
- Soft labels (the format cannot express them).
