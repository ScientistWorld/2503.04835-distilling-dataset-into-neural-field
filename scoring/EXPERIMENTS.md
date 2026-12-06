# Experiments

## cifar10_ipc1_budget_matched

**What it establishes.** How much of CIFAR-10's training signal a submission can pack into a storage budget of one input-sized image per class (30,720 stored values in total). Quality is measured by what the stored data can teach: fresh classifiers trained only on the decoded synthetic set are tested on real images they never saw. A method scores higher by making the stored values more useful for training, not by storing more.

**What is held fixed.**
- The evaluator owns the budget, the class count, the decoding of each accepted format, the classifier (ConvNetD3), its training protocol (1,000 epochs, DSA augmentation, 5 seeded runs), the preprocessing and the test images.
- The hidden test is the full 10,000-image CIFAR-10 test split, which never appears in the workspace. The visible dev slice (5,000 training-batch images) has comparable difficulty: the reference scores 55.6% on dev and 54.8% on test.

**Scored quantities.**
- `test_accuracy`: the primary quantity, coefficient 1.0.
- `test_nll` and `worst_class_accuracy`: secondary, coefficient 0.2 each. They penalise synthetic sets that train confidently wrong classifiers or leave a class uncovered.

**Constraints.** Two pass/fail gates apply; failing either is a failed run with the worst value of every metric.
- **Budget:** at most 30,720 stored values, and a well-formed artifact. The budget cannot be traded for accuracy, and saving budget earns nothing.
- **Consistency:** test accuracy may not run ahead of accuracy on held-out training-distribution images by more than 1.5 pp. Synthetic sets built from the test split itself show exactly that signature.

**Reference points (hidden test, mean of 5 classifier runs):**

| | test accuracy (%) |
|---|---|
| reference | 54.8 (55.2 ± 0.4 over 3 training seeds) |
| one optimised input-sized image per class | 26.0 |
| one random real image per class | 19.3 |
| best of 200 random real sets, selected on dev | 19.9 |
| class-mean images | 23.0 |
| four 16×16 real images per class | 25.0 |
| the full 50k training set, for scale (not a valid submission) | ≈ 86 |

Differences below about 1 pp between single runs are within seed noise.
