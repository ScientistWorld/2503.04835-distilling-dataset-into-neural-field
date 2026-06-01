# Problem

Compress a labeled image classification training set into a much smaller synthetic set that can train a fresh classifier to high test accuracy.

This workspace evaluates the CIFAR-10 setting with a storage budget equal to one input-sized CIFAR-10 image per class. A candidate method must write an artifact containing synthetic `images`, `labels`, and metadata describing its storage usage. The evaluator trains new randomly initialized classifiers on that artifact and reports test accuracy on the real CIFAR-10 test split.

The problem definition is method-agnostic. Future methods may generate their synthetic artifact however they choose, as long as they use the same CIFAR-10 splits, preprocessing, labels, and storage-budget reporting.
