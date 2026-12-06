# Overview

This workspace reproduces the core claim of "Distilling Dataset into Neural Field" (DDiF, Shin et al., ICLR 2025) on CIFAR-10 at IPC=1. Under a storage budget of one input-sized image per class, a synthetic set stored as small neural fields, one SIREN per decoded image, trains a fresh classifier much better than one optimised input-sized image per class distilled with the same objective.

The workspace contains:
- the DDiF implementation with the paper's distribution-matching (DM) loss;
- the input-sized ("Vanilla") DM baseline;
- the CIFAR-10 train pool and dev slice;
- a dev-slice evaluator (`eval/train/`) and a hidden-test evaluator (`eval/test/`). Both decode a saved artifact, enforce the budget themselves and train fresh ConvNetD3 classifiers on it.

| method (`checkpoints/`) | hidden test acc. (%) | test NLL | worst class (%) | stored values / class | decoded images / class |
|---|---|---|---|---|---|
| `ddif_dm` (reference, seed 0) | 54.80 | 1.790 | 31.4 | 2,997 | 37 |
| `ddif_dm`, 3 training seeds | 55.16 ± 0.41 | 1.780 | 32.9 | 2,997 | 37 |
| `input_dm` (baseline, seed 0) | 25.98 | 4.459 | 9.3 | 3,072 | 1 |

The paper reports 66.5 ± 0.4 (DDiF) vs 46.3 ± 0.8 (Vanilla) on this setting with trajectory matching and ZCA whitening (Table 10). This gym uses the paper's DM loss, which the paper itself uses for its 256-resolution ImageNet results and in Table 4. The direction and size of the effect reproduce (+29 pp here, +20 pp in the paper). A stronger optimiser of the same parameterisation scores higher on this test (about +2 pp, paired over 3 seeds; see `HARDENING.md`).
