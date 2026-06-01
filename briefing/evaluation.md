# Evaluation

The main experiment is `cifar10_ipc1_budget_matched`.

Inputs to evaluation are PyTorch artifact files with:
- `images`: synthetic images shaped `[N, 3, 32, 32]`, normalized with CIFAR-10 channel statistics.
- `labels`: integer CIFAR-10 labels shaped `[N]`.
- `metadata`: a dictionary with storage-budget fields, including `stored_parameters_per_class`.

Artifacts may either store synthetic images directly or store a compact decoder
state plus configuration that the evaluator can expand into synthetic images.
For direct-image artifacts, the image tensor itself is counted as stored data.
For decoder artifacts, the saved floating-point decoder parameters are counted
against the storage budget.

`scripts/evaluate.sh` calls `eval/evaluate_synthetic.py`. The evaluator trains fresh ConvNet classifiers from scratch on the synthetic artifact, then measures accuracy on the real CIFAR-10 test set. The reported benefit metric is `test_accuracy`. Constraint metrics are `stored_parameters_per_class`, `budget_ratio_vs_input_ipc`, and `decoded_instances_per_class`.

The evaluator does not import method code and does not regenerate synthetic data. Any future method can be scored by writing the same artifact format.
