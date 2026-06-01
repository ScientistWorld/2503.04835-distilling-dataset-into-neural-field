# Experiments

## cifar10_ipc1_budget_matched

This experiment asks whether a compact synthetic training artifact can train a new CIFAR-10 classifier better than a one-image-per-class input-sized synthetic baseline under the same storage budget.

The evaluator trains fresh ConvNets on saved synthetic artifacts and reports test accuracy. It also records NLL, worst-class accuracy, horizontal-flip robustness, and storage use so future improvements cannot win by storing more data or by improving only easy classes.

The same artifact is also evaluated at 64x64. Neural-field artifacts are decoded on a denser coordinate grid, while input-sized artifacts are resized with interpolation, testing the paper's resolution-adaptiveness claim.
