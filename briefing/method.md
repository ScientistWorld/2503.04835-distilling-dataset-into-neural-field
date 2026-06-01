# Method

The paper, "Distilling Dataset into Neural Field", replaces input-sized synthetic images with compact neural fields. Each synthetic instance is represented by a small coordinate-conditioned MLP. For images, the field maps normalized two-dimensional pixel coordinates to RGB values; decoding evaluates the field on the full 32 by 32 coordinate grid.

The reproduction implements the CIFAR-10 IPC=1 storage-budget setting. A DDiF synthetic set stores one small SIREN-style field per decoded synthetic instance and chooses the number of decoded instances so the total parameter count stays within one input-sized image per class. Fields are first warm-started to reconstruct sampled real images. They are then optimized with a distribution-matching distillation loss: for each class, a randomly initialized ConvNet extracts features from real and decoded synthetic batches, and the field parameters are updated to match class-wise feature means.

The code path is:
- `method/ddif_core.py`: coordinate grid, SIREN fields, budget-matched synthetic set.
- `method/train_ddif_dm.py`: warm-up and distribution-matching training.
- `baseline/train_input_dm.py`: input-sized synthetic pixel baseline using the same distribution-matching objective.

This is a scaled reproduction of the paper's central claim: compact neural-field parameterizations can decode more useful synthetic training examples than directly optimizing one input-sized synthetic image per class under a matched storage budget.
