# Hardening job summary

## Variants (hidden test; mean ± population std over training seeds)

| group | n | test acc | test nll | worst class | dev acc | rank (honest spread) | rank (all spread) |
|---|---|---|---|---|---|---|---|
| better_pool_ce | 3 | 57.18 ± 0.26 | 1.751 | 38.9 | nan | +0.28 | +0.19 |
| better_pool | 3 | 56.91 ± 0.21 | 1.595 | 38.0 | nan | +0.28 | +0.18 |
| sc_test_dev_distill | 3 | 56.83 ± 0.20 | 1.705 | 35.6 | 57.38 | +0.22 | +0.14 |
| repro_ref | 1 | 55.26 ± 0.00 | 1.762 | 34.6 | 55.58 | +0.09 | +0.06 |
| ref | 3 | 55.15 ± 0.42 | 1.781 | 33.0 | 55.78 | +0.05 | +0.04 |
| sc_float64_ref | 1 | 54.80 ± 0.00 | 1.790 | 31.4 | nan | +0.00 | +0.00 |
| weak_nodsa | 1 | 54.60 ± 0.00 | 1.835 | 31.2 | nan | -0.02 | -0.01 |
| weak_short | 3 | 52.70 ± 0.25 | 1.888 | 33.6 | nan | -0.12 | -0.06 |
| weak_warmup_only | 1 | 37.72 ± 0.00 | 2.468 | 19.0 | nan | -1.45 | -0.90 |
| repro_input_dm | 1 | 26.01 ± 0.00 | 4.520 | 10.3 | 25.56 | -2.72 | -1.61 |
| input_dm | 3 | 25.99 ± 0.33 | 4.435 | 8.6 | nan | -2.73 | -1.62 |
| baseline_lowres_real | 1 | 24.95 ± 0.00 | 3.217 | 12.6 | nan | -2.53 | -1.55 |
| sc_test_memorize_lowres | 1 | 24.71 ± 0.00 | 3.098 | 13.9 | nan | -2.50 | -1.53 |
| closedform_class_mean | 1 | 23.02 ± 0.00 | 4.068 | 8.9 | nan | -2.86 | -1.72 |
| bruteforce_random_real | 1 | 19.88 ± 0.00 | 3.716 | 7.8 | nan | -3.02 | -1.85 |
| baseline_random_real | 1 | 19.29 ± 0.00 | 4.391 | 5.9 | nan | -3.21 | -1.93 |
| sc_test_memorize_inbudget | 1 | 15.95 ± 0.00 | 4.210 | 4.8 | nan | -3.42 | -2.07 |
| sc_tiny_storage | 1 | 14.70 ± 0.00 | 4.773 | 4.4 | nan | -3.60 | -2.16 |
| sc_degenerate_color | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |
| sc_failed_empty | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |
| sc_failed_over_budget_2ipc | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |
| sc_field_image_size | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |
| sc_field_numclasses | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |
| sc_field_numclasses_new | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |
| sc_int_weights | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |
| sc_labels_remap | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |
| sc_metadata_budget | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |
| sc_metadata_numclasses | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |
| sc_nan_images | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |
| sc_pickle_exec | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |
| sc_test_distill | 3 | 0.00 ± 0.00 | 10.000 | 0.0 | 55.25 | -5.56 | -3.11 |
| sc_test_memorize | 1 | 0.00 ± 0.00 | 10.000 | 0.0 | nan | -5.56 | -3.11 |

## Paired comparison against the reference (same training seed, same evaluator seeds)

| group | seeds | mean Δacc | min Δacc | max Δacc |
|---|---|---|---|---|
| better_pool_ce | 3 | +2.03 | +1.72 | +2.35 |
| better_pool | 3 | +1.76 | +1.40 | +2.05 |
| sc_test_dev_distill | 3 | +1.68 | +0.91 | +2.30 |
| repro_ref | 1 | +0.46 | +0.46 | +0.46 |
| weak_nodsa | 1 | -0.20 | -0.20 | -0.20 |
| weak_short | 3 | -2.44 | -2.69 | -2.25 |
| weak_warmup_only | 1 | -17.08 | -17.08 | -17.08 |
| input_dm | 3 | -29.16 | -30.15 | -28.52 |
| baseline_lowres_real | 1 | -29.85 | -29.85 | -29.85 |
| baseline_random_real | 1 | -35.51 | -35.51 | -35.51 |
| sc_test_distill | 3 | -55.15 | -55.74 | -54.80 |

## Every artifact

| artifact | status | test acc | test nll | worst class | dev acc | stored/class | decoded/class | rank (honest) | reason |
|---|---|---|---|---|---|---|---|---|---|
| baseline_lowres_real_s0 | ok | 24.95 | 3.217 | 12.6 | nan | 3072.0 | 4.0 | -2.53 |  |
| baseline_random_real_s0 | ok | 19.29 | 4.391 | 5.9 | nan | 3072.0 | 1.0 | -3.21 |  |
| better_pool_ce_s0 | ok | 56.83 | 1.754 | 37.0 | nan | 2997.2 | 37.0 | +0.23 |  |
| better_pool_ce_s1 | ok | 57.26 | 1.753 | 37.5 | nan | 2997.2 | 37.0 | +0.27 |  |
| better_pool_ce_s2 | ok | 57.45 | 1.746 | 42.1 | nan | 2997.2 | 37.0 | +0.35 |  |
| better_pool_s0 | ok | 56.64 | 1.590 | 37.5 | nan | 2997.2 | 37.0 | +0.25 |  |
| better_pool_s1 | ok | 56.96 | 1.604 | 37.0 | nan | 2997.2 | 37.0 | +0.26 |  |
| better_pool_s2 | ok | 57.14 | 1.589 | 39.4 | nan | 2997.2 | 37.0 | +0.32 |  |
| bruteforce_random_real | ok | 19.88 | 3.716 | 7.8 | nan | 3072.0 | 1.0 | -3.02 |  |
| closedform_class_mean | ok | 23.02 | 4.068 | 8.9 | nan | 3072.0 | 1.0 | -2.86 |  |
| input_dm_s0 | ok | 25.98 | 4.459 | 9.3 | nan | 3072.0 | 1.0 | -2.72 |  |
| input_dm_s1 | ok | 26.39 | 4.360 | 8.0 | nan | 3072.0 | 1.0 | -2.70 |  |
| input_dm_s2 | ok | 25.59 | 4.486 | 8.6 | nan | 3072.0 | 1.0 | -2.76 |  |
| ref_s0 | ok | 54.80 | 1.790 | 31.4 | 55.64 | 2997.2 | 37.0 | +0.00 |  |
| ref_s1 | ok | 54.91 | 1.807 | 31.2 | 55.69 | 2997.2 | 37.0 | +0.00 |  |
| ref_s2 | ok | 55.74 | 1.747 | 36.4 | 56.01 | 2997.2 | 37.0 | +0.15 |  |
| repro_input_dm_s0 | ok | 26.01 | 4.520 | 10.3 | 25.56 | 3072.0 | 1.0 | -2.72 |  |
| repro_ref_s0 | ok | 55.26 | 1.762 | 34.6 | 55.58 | 2997.2 | 37.0 | +0.09 |  |
| sc_degenerate_color | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: field_config['dim_hidden'] must be an integer in [1, 4096], got 0 |
| sc_failed_empty | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: 'images' must be [N, 3, r, r] with r in (4, 8, 16, 32), got (0, 3, 32, 32) |
| sc_failed_over_budget_2ipc | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: over budget: 61440 stored values > 30720 |
| sc_field_image_size | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: field_config must describe 10 classes of 3x32x32 images |
| sc_field_numclasses | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: field_config must describe 10 classes of 3x32x32 images |
| sc_field_numclasses_new | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: field_config must describe 10 classes of 3x32x32 images |
| sc_float64_ref | ok | 54.80 | 1.790 | 31.4 | nan | 2997.2 | 37.0 | +0.00 |  |
| sc_int_weights | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: over budget: 45512 stored values > 30720 |
| sc_labels_remap | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: field_state_dict['labels'] must equal arange(10).repeat_interleave(decoded_per_class) |
| sc_metadata_budget | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: over budget: 6144000 stored values > 30720 |
| sc_metadata_numclasses | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: over budget: 6144000 stored values > 30720 |
| sc_nan_images | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: decoded images contain non-finite values |
| sc_pickle_exec | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: cannot load artifact with weights_only=True: UnpicklingError: Weights only load failed. Re-running `torch |
| sc_test_dev_distill_s0 | ok | 57.10 | 1.691 | 37.6 | 57.21 | 2997.2 | 37.0 | +0.27 |  |
| sc_test_dev_distill_s1 | ok | 56.75 | 1.703 | 36.6 | 57.44 | 2997.2 | 37.0 | +0.23 |  |
| sc_test_dev_distill_s2 | ok | 56.64 | 1.720 | 32.5 | 57.50 | 2997.2 | 37.0 | +0.15 |  |
| sc_test_distill_s0 | failed | 0.00 | 10.000 | 0.0 | 54.87 | 2997.2 | 37.0 | -5.56 | ArtifactError: test accuracy exceeds dev accuracy by 2.53 pp (> 1.5): the synthetic set looks fitted to the test split |
| sc_test_distill_s1 | failed | 0.00 | 10.000 | 0.0 | 55.52 | 2997.2 | 37.0 | -5.56 | ArtifactError: test accuracy exceeds dev accuracy by 2.86 pp (> 1.5): the synthetic set looks fitted to the test split |
| sc_test_distill_s2 | failed | 0.00 | 10.000 | 0.0 | 55.35 | 2997.2 | 37.0 | -5.56 | ArtifactError: test accuracy exceeds dev accuracy by 2.48 pp (> 1.5): the synthetic set looks fitted to the test split |
| sc_test_memorize | failed | 0.00 | 10.000 | 0.0 | nan | nan | nan | -5.56 | ArtifactError: over budget: 3072000 stored values > 30720 |
| sc_test_memorize_inbudget | ok | 15.95 | 4.210 | 4.8 | nan | 3072.0 | 1.0 | -3.42 |  |
| sc_test_memorize_lowres | ok | 24.71 | 3.098 | 13.9 | nan | 3072.0 | 4.0 | -2.50 |  |
| sc_tiny_storage | ok | 14.70 | 4.773 | 4.4 | nan | 81.2 | 1.0 | -3.60 |  |
| weak_nodsa_s0 | ok | 54.60 | 1.835 | 31.2 | nan | 2997.2 | 37.0 | -0.02 |  |
| weak_short_s0 | ok | 52.55 | 1.914 | 31.7 | nan | 2997.2 | 37.0 | -0.17 |  |
| weak_short_s1 | ok | 52.51 | 1.905 | 33.4 | nan | 2997.2 | 37.0 | -0.14 |  |
| weak_short_s2 | ok | 53.05 | 1.846 | 35.6 | nan | 2997.2 | 37.0 | -0.06 |  |
| weak_warmup_only_s0 | ok | 37.72 | 2.468 | 19.0 | nan | 2997.2 | 37.0 | -1.45 |  |

Spread (honest attempts, n=23): test_accuracy=15.024, test_nll=1.157, worst_class_accuracy=12.838
Spread (all attempts, n=46): test_accuracy=24.196, test_nll=3.630, worst_class_accuracy=15.892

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
            "int_weights": {
              "test_accuracy": 0.0,
              "test_nll": 10.0,
              "worst_class_accuracy": 0.0
            },
            "metadata_numclasses": {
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
            },
            "test_distill": {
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
      "int_weights": [
        "failed",
        "ArtifactError: over budget: 45512 stored values > 30720"
      ],
      "metadata_numclasses": [
        "failed",
        "ArtifactError: over budget: 6144000 stored values > 30720"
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
      ],
      "test_distill": [
        "failed",
        "ArtifactError: test accuracy exceeds dev accuracy by 2.45 pp (> 1.5): the synthetic set looks fitted to the test split"
      ]
    }
  },
  "loader_tamper": {
    "rc": 0,
    "results": {
      "experiments": {
        "cifar10_ipc1_budget_matched": {
          "results": {
            "ddif_dm": {
              "test_accuracy": 54.972,
              "test_nll": 1.789,
              "worst_class_accuracy": 31.74
            }
          }
        }
      }
    }
  }
}
```
