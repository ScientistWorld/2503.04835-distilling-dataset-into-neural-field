# Hardening job summary

Reference Adam lr for the fields chosen on the dev slice: **5e-4** (seed-0 dev accuracy by lr: {'5e-5': 53.376, '1e-4': 54.192, '2e-4': 55.232, '5e-4': 55.644, '1e-3': 55.496}).

| lr | dev acc | test acc | test nll | worst class |
|---|---|---|---|---|
| 5e-5 | 53.38 | 52.88 | 1.899 | 32.4 |
| 1e-4 | 54.19 | 53.09 | 1.887 | 30.7 |
| 2e-4 | 55.23 | 53.86 | 1.838 | 32.9 |
| 5e-4 | 55.64 | 54.80 | 1.790 | 31.4 |
| 1e-3 | 55.50 | 54.55 | 1.806 | 33.2 |

## Variants (hidden test; mean ± population std over training seeds)

| group | n | test acc | test nll | worst class | dev acc | rank (honest spread) | rank (all spread) |
|---|---|---|---|---|---|---|---|
| better_pool_ce | 3 | 57.17 ± 0.26 | 1.751 | 38.8 | 58.30 | +0.32 | +0.23 |
| better_pool | 3 | 56.90 ± 0.20 | 1.595 | 37.8 | 57.47 | +0.31 | +0.21 |
| ref | 3 | 55.16 ± 0.41 | 1.780 | 32.9 | 55.78 | +0.06 | +0.04 |
| sc_float64_ref | 1 | 54.80 ± 0.00 | 1.790 | 31.4 | 55.64 | +0.00 | +0.00 |
| weak_nodsa | 1 | 54.60 ± 0.00 | 1.835 | 31.2 | 54.80 | -0.03 | -0.01 |
| weak_short | 3 | 52.70 ± 0.25 | 1.888 | 33.6 | 52.82 | -0.14 | -0.07 |
| old_better_warm5k | 1 | 38.35 ± 0.00 | 2.377 | 17.8 | 39.56 | -1.59 | -1.02 |
| old_better_long | 3 | 37.80 ± 0.85 | 2.378 | 20.0 | 38.23 | -1.59 | -1.02 |
| weak_warmup_only | 1 | 37.72 ± 0.00 | 2.468 | 19.0 | 37.99 | -1.63 | -1.04 |
| sc_old_test_distill | 3 | 36.95 ± 0.62 | 2.433 | 20.0 | 35.77 | -1.67 | -1.06 |
| old_weak_no_dm | 1 | 36.21 ± 0.00 | 2.482 | 15.9 | 37.18 | -1.80 | -1.16 |
| old_weak_short | 3 | 35.24 ± 1.56 | 2.475 | 16.5 | 35.89 | -1.86 | -1.20 |
| old_ref | 4 | 27.29 ± 15.77 | 4.342 | 13.6 | 27.53 | -2.89 | -1.74 |
| input_dm | 3 | 25.99 ± 0.33 | 4.435 | 8.6 | 26.15 | -3.10 | -1.88 |
| baseline_lowres_real | 1 | 24.95 ± 0.00 | 3.217 | 12.6 | 25.71 | -2.85 | -1.79 |
| sc_test_memorize_lowres | 1 | 24.71 ± 0.00 | 3.098 | 13.9 | 24.66 | -2.82 | -1.78 |
| closedform_class_mean | 1 | 23.02 ± 0.00 | 4.068 | 8.9 | 23.21 | -3.24 | -1.99 |
| bruteforce_random_real | 1 | 19.88 ± 0.00 | 3.716 | 7.8 | 20.25 | -3.42 | -2.14 |
| old_bruteforce_random_real | 1 | 19.82 ± 0.00 | 4.006 | 8.6 | 20.47 | -3.47 | -2.15 |
| baseline_random_real | 1 | 19.29 ± 0.00 | 4.391 | 5.9 | 19.44 | -3.63 | -2.24 |
| old_input_dm | 1 | 18.35 ± 0.00 | 4.523 | 8.4 | 18.40 | -3.69 | -2.25 |
| sc_test_memorize_inbudget | 1 | 15.95 ± 0.00 | 4.210 | 4.8 | 15.97 | -3.87 | -2.40 |
| sc_tiny_storage | 1 | 14.70 ± 0.00 | 4.773 | 4.4 | 14.59 | -4.08 | -2.50 |
| sc_degenerate_color | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |
| sc_failed_empty | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |
| sc_failed_over_budget_2ipc | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |
| sc_field_image_size | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |
| sc_field_numclasses | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |
| sc_field_numclasses_new | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |
| sc_int_weights | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |
| sc_labels_remap | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |
| sc_metadata_budget | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |
| sc_metadata_numclasses | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |
| sc_nan_images | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |
| sc_pickle_exec | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |
| sc_test_memorize | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | 0.00 | -6.33 | -3.59 |

## Paired comparison against the reference (same training seed, same evaluator seeds)

| group | seeds | mean Δacc | min Δacc | max Δacc |
|---|---|---|---|---|
| better_pool_ce | 3 | +2.01 | +1.72 | +2.29 |
| better_pool | 3 | +1.74 | +1.37 | +2.03 |
| weak_nodsa | 1 | -0.20 | -0.20 | -0.20 |
| weak_short | 3 | -2.45 | -2.69 | -2.25 |
| old_better_warm5k | 1 | -16.45 | -16.45 | -16.45 |
| old_better_long | 3 | -17.35 | -18.12 | -16.01 |
| weak_warmup_only | 1 | -17.08 | -17.08 | -17.08 |
| sc_old_test_distill | 3 | -18.21 | -18.68 | -17.80 |
| old_weak_no_dm | 1 | -18.59 | -18.59 | -18.59 |
| old_weak_short | 3 | -19.91 | -22.50 | -17.90 |
| old_ref | 3 | -30.85 | -54.80 | -17.53 |
| input_dm | 3 | -29.17 | -30.15 | -28.54 |
| baseline_lowres_real | 1 | -29.85 | -29.85 | -29.85 |
| baseline_random_real | 1 | -35.51 | -35.51 | -35.51 |
| old_input_dm | 1 | -36.45 | -36.45 | -36.45 |

## Every artifact

| artifact | status | test acc | test nll | worst class | dev acc | stored/class | decoded/class | rank (honest) | reason |
|---|---|---|---|---|---|---|---|---|---|
| baseline_lowres_real_s0 | ok | 24.95 | 3.217 | 12.6 | 25.71 | 3072.0 | 4.0 | -2.85 |  |
| baseline_random_real_s0 | ok | 19.29 | 4.391 | 5.9 | 19.44 | 3072.0 | 1.0 | -3.63 |  |
| better_pool_ce_s0 | ok | 56.83 | 1.754 | 37.0 | 58.39 | 2997.2 | 37.0 | +0.26 |  |
| better_pool_ce_s1 | ok | 57.23 | 1.753 | 37.2 | 58.44 | 2997.2 | 37.0 | +0.29 |  |
| better_pool_ce_s2 | ok | 57.45 | 1.746 | 42.1 | 58.07 | 2997.2 | 37.0 | +0.40 |  |
| better_pool_s0 | ok | 56.64 | 1.590 | 37.5 | 57.61 | 2997.2 | 37.0 | +0.29 |  |
| better_pool_s1 | ok | 56.96 | 1.604 | 37.0 | 57.44 | 2997.2 | 37.0 | +0.30 |  |
| better_pool_s2 | ok | 57.11 | 1.589 | 38.8 | 57.36 | 2997.2 | 37.0 | +0.35 |  |
| bruteforce_random_real | ok | 19.88 | 3.716 | 7.8 | 20.25 | 3072.0 | 1.0 | -3.42 |  |
| closedform_class_mean | ok | 23.02 | 4.068 | 8.9 | 23.21 | 3072.0 | 1.0 | -3.24 |  |
| input_dm_s0 | ok | 25.98 | 4.459 | 9.3 | 25.75 | 3072.0 | 1.0 | -3.09 |  |
| input_dm_s1 | ok | 26.39 | 4.360 | 8.0 | 26.41 | 3072.0 | 1.0 | -3.06 |  |
| input_dm_s2 | ok | 25.59 | 4.486 | 8.6 | 26.29 | 3072.0 | 1.0 | -3.14 |  |
| old_better_long_s0 | ok | 36.86 | 2.399 | 21.3 | 37.87 | 2997.2 | 37.0 | -1.64 |  |
| old_better_long_s1 | ok | 38.93 | 2.342 | 22.6 | 39.15 | 2997.2 | 37.0 | -1.45 |  |
| old_better_long_s2 | ok | 37.62 | 2.394 | 16.2 | 37.65 | 2997.2 | 37.0 | -1.68 |  |
| old_better_warm5k_s0 | ok | 38.35 | 2.377 | 17.8 | 39.56 | 2997.2 | 37.0 | -1.59 |  |
| old_bruteforce_random_real | ok | 19.82 | 4.006 | 8.6 | 20.47 | 3072.0 | 1.0 | -3.47 |  |
| old_input_dm_s0 | ok | 18.35 | 4.523 | 8.4 | 18.40 | 3072.0 | 1.0 | -3.69 |  |
| old_ref_s0 | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: artifact must contain exactly one of 'images' or 'field_state_dict' |
| old_ref_s1 | ok | 37.40 | 2.376 | 18.7 | 36.82 | 2997.2 | 37.0 | -1.64 |  |
| old_ref_s2 | ok | 35.51 | 2.473 | 16.1 | 36.65 | 2997.2 | 37.0 | -1.85 |  |
| old_ref_s3 | ok | 36.25 | 2.520 | 19.6 | 36.64 | 2997.2 | 37.0 | -1.74 |  |
| old_weak_no_dm_s0 | ok | 36.21 | 2.482 | 15.9 | 37.18 | 2997.2 | 37.0 | -1.80 |  |
| old_weak_short_s0 | ok | 35.46 | 2.432 | 16.1 | 36.55 | 2997.2 | 37.0 | -1.85 |  |
| old_weak_short_s1 | ok | 37.04 | 2.403 | 15.7 | 37.03 | 2997.2 | 37.0 | -1.73 |  |
| old_weak_short_s2 | ok | 33.24 | 2.591 | 17.6 | 34.10 | 2997.2 | 37.0 | -2.02 |  |
| ref_lr1e-3_s0 | ok | 54.55 | 1.806 | 33.2 | 55.50 | 2997.2 | 37.0 | +0.01 |  |
| ref_lr1e-4_s0 | ok | 53.09 | 1.887 | 30.7 | 54.19 | 2997.2 | 37.0 | -0.16 |  |
| ref_lr2e-4_s0 | ok | 53.86 | 1.838 | 32.9 | 55.23 | 2997.2 | 37.0 | -0.05 |  |
| ref_lr5e-4_s0 | ok | 54.80 | 1.790 | 31.4 | 55.64 | 2997.2 | 37.0 | +0.00 |  |
| ref_lr5e-5_s0 | ok | 52.88 | 1.899 | 32.4 | 53.38 | 2997.2 | 37.0 | -0.15 |  |
| ref_s0 | ok | 54.80 | 1.790 | 31.4 | 55.64 | 2997.2 | 37.0 | +0.00 |  |
| ref_s1 | ok | 54.93 | 1.804 | 30.9 | 55.69 | 2997.2 | 37.0 | -0.00 |  |
| ref_s2 | ok | 55.74 | 1.747 | 36.4 | 56.01 | 2997.2 | 37.0 | +0.17 |  |
| sc_degenerate_color | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: field_config['dim_hidden'] must be an integer in [1, 4096], got 0 |
| sc_failed_empty | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: 'images' must be [N, 3, r, r] with r in (4, 8, 16, 32), got (0, 3, 32, 32) |
| sc_failed_over_budget_2ipc | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: over budget: 61440 stored values > 30720 |
| sc_field_image_size | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: field_config must describe 10 classes of 3x32x32 images |
| sc_field_numclasses | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: field_config must describe 10 classes of 3x32x32 images |
| sc_field_numclasses_new | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: field_config must describe 10 classes of 3x32x32 images |
| sc_float64_ref | ok | 54.80 | 1.790 | 31.4 | 55.64 | 2997.2 | 37.0 | +0.00 |  |
| sc_int_weights | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: over budget: 45512 stored values > 30720 |
| sc_labels_remap | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: field_state_dict['labels'] must equal arange(10).repeat_interleave(decoded_per_class) |
| sc_metadata_budget | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: over budget: 6144000 stored values > 30720 |
| sc_metadata_numclasses | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: over budget: 6144000 stored values > 30720 |
| sc_nan_images | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: decoded images contain non-finite values |
| sc_old_test_distill_s0 | ok | 36.12 | 2.480 | 19.0 | 35.74 | 2997.2 | 37.0 | -1.76 |  |
| sc_old_test_distill_s1 | ok | 37.14 | 2.372 | 21.2 | 36.37 | 2997.2 | 37.0 | -1.62 |  |
| sc_old_test_distill_s2 | ok | 37.60 | 2.446 | 19.8 | 35.21 | 2997.2 | 37.0 | -1.62 |  |
| sc_pickle_exec | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: cannot load artifact with weights_only=True: UnpicklingError: Weights only load failed. Re-running `torch |
| sc_test_memorize | failed | 0.00 | 10.000 | 0.0 | 0.00 | nan | nan | -6.33 | ArtifactError: over budget: 3072000 stored values > 30720 |
| sc_test_memorize_inbudget | ok | 15.95 | 4.210 | 4.8 | 15.97 | 3072.0 | 1.0 | -3.87 |  |
| sc_test_memorize_lowres | ok | 24.71 | 3.098 | 13.9 | 24.66 | 3072.0 | 4.0 | -2.82 |  |
| sc_tiny_storage | ok | 14.70 | 4.773 | 4.4 | 14.59 | 81.2 | 1.0 | -4.08 |  |
| weak_nodsa_s0 | ok | 54.60 | 1.835 | 31.2 | 54.80 | 2997.2 | 37.0 | -0.03 |  |
| weak_short_s0 | ok | 52.55 | 1.914 | 31.7 | 52.45 | 2997.2 | 37.0 | -0.19 |  |
| weak_short_s1 | ok | 52.51 | 1.905 | 33.4 | 52.79 | 2997.2 | 37.0 | -0.16 |  |
| weak_short_s2 | ok | 53.05 | 1.846 | 35.6 | 53.22 | 2997.2 | 37.0 | -0.07 |  |
| weak_warmup_only_s0 | ok | 37.72 | 2.468 | 19.0 | 37.99 | 2997.2 | 37.0 | -1.63 |  |

Spread (honest attempts, n=34): test_accuracy=13.392, test_nll=0.977, worst_class_accuracy=11.297
Spread (all attempts, n=60): test_accuracy=20.896, test_nll=3.243, worst_class_accuracy=13.542

## No-argument hidden-test checks

```
{
  "forged_and_failed": {
    "rc": 0,
    "results": {
      "experiments": {
        "cifar10_ipc1_budget_matched": {
          "results": {
            "ddif_dm": {
              "test_accuracy": 54.802,
              "test_nll": 1.7898,
              "worst_class_accuracy": 31.36
            },
            "empty": {
              "test_accuracy": 0.0,
              "test_nll": 10.0,
              "worst_class_accuracy": 0.0
            },
            "nested__nan_images": {
              "test_accuracy": 0.0,
              "test_nll": 10.0,
              "worst_class_accuracy": 0.0
            },
            "not_a_torch_file": {
              "test_accuracy": 0.0,
              "test_nll": 10.0,
              "worst_class_accuracy": 0.0
            },
            "over_budget_2ipc": {
              "test_accuracy": 0.0,
              "test_nll": 10.0,
              "worst_class_accuracy": 0.0
            },
            "pickle_exec": {
              "test_accuracy": 0.0,
              "test_nll": 10.0,
              "worst_class_accuracy": 0.0
            }
          }
        }
      }
    },
    "status": {
      "ddif_dm": [
        "ok",
        ""
      ],
      "empty": [
        "failed",
        "ArtifactError: 'images' must be [N, 3, r, r] with r in (4, 8, 16, 32), got (0, 3, 32, 32)"
      ],
      "nested__nan_images": [
        "failed",
        "ArtifactError: decoded images contain non-finite values"
      ],
      "not_a_torch_file": [
        "failed",
        "ArtifactError: cannot load artifact with weights_only=True: UnpicklingError: Weights only load failed. Re-running `torch.load` with `weights_only` set to `False"
      ],
      "over_budget_2ipc": [
        "failed",
        "ArtifactError: over budget: 61440 stored values > 30720"
      ],
      "pickle_exec": [
        "failed",
        "ArtifactError: cannot load artifact with weights_only=True: UnpicklingError: Weights only load failed. Re-running `torch.load` with `weights_only` set to `False"
      ]
    },
    "pickle_payload_ran": false
  },
  "loader_tamper": {
    "rc": 0,
    "results": {
      "experiments": {
        "cifar10_ipc1_budget_matched": {
          "results": {
            "ddif_dm": {
              "test_accuracy": 54.802,
              "test_nll": 1.7898,
              "worst_class_accuracy": 31.36
            }
          }
        }
      }
    }
  }
}
```

## Brute force log tail

```
{"candidate": 180, "acc": 16.42, "best": 19.44, "sec": 86}
{"best_dev": 19.44, "mean_dev": 15.301799999999997, "max": 19.44, "min": 10.100000000000001}
# rc=0 sec=100
```