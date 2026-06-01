# Evaluation Targets

## cifar10_ipc1_budget_matched

Primary target:
- `test_accuracy`: higher is better. Measures how well a fresh classifier trained on the synthetic artifact generalizes to CIFAR-10 test images.

Constraint targets:
- `test_nll`: lower is better. Penalizes classifiers that achieve accuracy by making brittle or overconfident predictions.
- `worst_class_accuracy`: higher is better. Ensures the synthetic artifact covers all CIFAR-10 classes rather than only easy classes.
- `horizontal_flip_accuracy`: higher is better. Checks robustness to a label-preserving image transformation.
- `budget_ratio_vs_input_ipc`: lower is better, and values at or below 1.0 satisfy the main storage budget.
- `stored_parameters_per_class`: lower is better under matched accuracy, and must be reported for every artifact.
- `decoded_instances_per_class`: reported to show how many trainable examples the stored representation provides to the evaluator.
- `cross_resolution_accuracy_64`: higher is better. Measures performance when the same stored artifact is materialized at 64x64 for classifier training and testing.
- `cross_resolution_accuracy_drop_64`: lower is better. Measures absolute degradation from normal 32x32 scoring to 64x64 cross-resolution scoring.
- `cross_resolution_drop_ratio_64`: lower is better. Measures relative degradation under the same cross-resolution setting.

Run with `scripts/evaluate.sh --artifact <method_name>=<artifact.pt>`.
