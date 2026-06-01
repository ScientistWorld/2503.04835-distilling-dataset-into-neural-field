# Evaluation Targets

## cifar10_ipc1_budget_matched

Primary target:
- `test_accuracy`: higher is better. Measures how well a fresh classifier trained on the synthetic artifact generalizes to CIFAR-10 test images.

Constraint targets:
- `budget_ratio_vs_input_ipc`: lower is better, and values at or below 1.0 satisfy the main storage budget.
- `stored_parameters_per_class`: lower is better under matched accuracy, and must be reported for every artifact.
- `decoded_instances_per_class`: reported to show how many trainable examples the stored representation provides to the evaluator.

Run with `scripts/evaluate.sh --artifacts <method_name>=<artifact.pt>`.
