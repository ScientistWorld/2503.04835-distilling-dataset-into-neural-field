# Method

**DDiF** parameterises each synthetic training instance as a neural field: a small coordinate network $F_\psi:\mathbb{R}^2\to\mathbb{R}^3$ that maps a normalised pixel coordinate to RGB. A decoded image is the field evaluated on the 32×32 coordinate grid in $[-1,1]^2$. Only the field parameters are stored, and the coordinates are free. A field is much smaller than an image, so the same budget holds many more decoded images.

**Reference configuration** (paper Table 8 and App. B.4, official DDiF code):
- SIREN fields with 2 hidden layers of width 6, `w0_initial = 30`, `w0 = 10`: 81 parameters per field.
- 37 fields per class: 10 × 37 × 81 + 2 = 29,972 stored values, within the 30,720 budget of one 3×32×32 image per class.
- **Warm-up:** each field is fitted by MSE (Adam, lr 5e-4, 5,000 steps) to a random real training image of its class.
- **Distillation, DM loss:** 20,000 iterations. Each iteration draws a freshly initialised ConvNetD3 (width 128, instance norm). It takes 256 real images per class and all decoded fields, applies the same per-class DSA augmentation (colour, crop, cutout, flip, scale, rotate) to both, and matches the per-class mean embeddings (squared L2, summed over classes). The field parameters are updated with Adam at lr 5e-4. The paper gives no CIFAR-10 DM value for this lr; it was chosen on the dev slice from {5e-5, 1e-4, 2e-4, 5e-4, 1e-3}.
- Labels are fixed one-hot, one class per field.

**Baseline (Vanilla / input-sized):** one 3×32×32 image per class, initialised from a real image and optimised with the same DM objective (SGD, lr 1, momentum 0.5, 20,000 iterations, as in the original DM code).

**Code:**
- `method/ddif_core.py`: coordinate grid, the batched bank of independent SIRENs, budget arithmetic, artifact export.
- `method/networks.py`: the ConvNetD3 feature extractor used for DM.
- `method/train_ddif_dm.py`: warm-up and DM distillation. `--pool-size`/`--ce-weight` enable an optional model-pool variant used to probe headroom.
- `baseline/train_input_dm.py`: the input-sized DM baseline.
- `data/augment.py`: DSA. `data/cifar.py`: the train pool and dev slice.

**Departures from the paper's CIFAR-10 setup:**
- The distillation loss is DM rather than trajectory matching. TM needs a bank of expert trajectories and long unrolled distillation, beyond this gym's budget.
- No ZCA whitening, which the paper applies with TM on CIFAR-10.

The field configuration, warm-up, DM iteration count, DSA and ConvNetD3 evaluation protocol (5 runs) are the paper's.
