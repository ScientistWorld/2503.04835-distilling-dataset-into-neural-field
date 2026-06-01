# Progress

## What Works

The workspace now contains a CIFAR-10 DDiF reproduction path:
- `method/ddif_core.py` implements coordinate-grid SIREN neural fields and a budget-matched decoded synthetic set.
- `method/train_ddif_dm.py` warm-starts fields with reconstruction and optimizes them with distribution matching.
- `baseline/train_input_dm.py` implements the input-sized synthetic pixel baseline under the same objective.
- `eval/evaluate_synthetic.py` evaluates saved artifacts without importing method code.

## Results

No reproduced scores are available yet. The first submitted job will write `scoring/scores.json`.

Reference target from the paper for CIFAR-10 IPC=1 input-sized storage appears in `scoring/reference.json`.

## Remaining

Run the first compute job, inspect `scoring/scores.json`, and iterate if DDiF does not outperform the input-sized baseline.

## Issues

The paper reports the strongest CIFAR-10 IPC=1 numbers with trajectory matching. This initial reproduction uses the same DDiF neural-field representation with distribution matching because it is lighter and still preserves the paper's central computational mechanism.

## Deviations from Paper

The paper evaluates several distillation objectives and large experiment grids. This workspace starts with CIFAR-10 IPC=1 and distribution matching to keep the first run within budget. The neural-field representation, coordinate decoding, storage-budget matching, and class-wise feature-matching distillation procedure are preserved.
