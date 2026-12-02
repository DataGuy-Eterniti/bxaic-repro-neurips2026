# Result tables

Generated from `results/*.csv` (see `scripts/aggregate.py`, `scripts/sensitivity.py`). GIN, split 0, 5,000 test molecules per task.

## Seven-task means against the paper (node explanations)

| Explainer | NE reproduced (mean ± pop. SD) | NE published (Table 10) | NE deviation | SE reproduced | SE published (Table 4) | SE deviation |
|---|---|---|---|---|---|---|
| Saliency | 0.591 ± 0.123 | 0.513 ± 0.124 | +0.078 | 0.838 ± 0.145 | 0.85 ± 0.12 | -0.012 |
| Deconvolution | 0.766 ± 0.120 | 0.788 ± 0.100 | -0.022 | 0.556 ± 0.281 | 0.81 ± 0.09 | -0.254 |
| InputXGradient | 0.543 ± 0.135 | 0.536 ± 0.137 | +0.007 | 0.673 ± 0.287 | 0.83 ± 0.14 | -0.157 |
| GuidedBackprop | 0.546 ± 0.132 | 0.408 ± 0.121 | +0.138 | 0.814 ± 0.161 | 0.87 ± 0.09 | -0.056 |
| IntegratedGradients | 0.413 ± 0.249 | 0.386 ± 0.260 | +0.027 | 0.754 ± 0.247 | 0.85 ± 0.13 | -0.096 |
| PGMExplainer | 0.978 ± 0.015 | 0.979 ± 0.020 | -0.001 | 0.707 ± 0.230 | 0.76 ± 0.18 | -0.053 |

## Per-task node NE

| Task | n | Saliency | Deconvolution | InputXGradient | GuidedBackprop | IntegratedGradients | PGMExplainer |
|---|---|---|---|---|---|---|---|
| B | 4,891 | 0.599 | 0.821 | 0.631 | 0.647 | 0.583 | 0.971 |
| P | 4,361 | 0.633 | 0.839 | 0.465 | 0.680 | 0.625 | 0.984 |
| X | 2,177 | 0.842 | 0.826 | 0.739 | 0.620 | 0.130 | 0.991 |
| indole | 3,153 | 0.464 | 0.787 | 0.437 | 0.397 | 0.264 | 0.971 |
| PAINS | 3,357 | 0.457 | 0.803 | 0.407 | 0.298 | 0.367 | 0.990 |
| rings-count | 76 | 0.632 | 0.474 | 0.711 | 0.618 | 0.816 | 0.947 |
| rings-max | 4,723 | 0.514 | 0.815 | 0.409 | 0.564 | 0.107 | 0.993 |

## Per-task node SE

| Task | n | Saliency | Deconvolution | InputXGradient | GuidedBackprop | IntegratedGradients | PGMExplainer |
|---|---|---|---|---|---|---|---|
| B | 109 | 0.997 | 0.741 | 1.000 | 0.998 | 1.000 | 0.984 |
| P | 639 | 0.996 | 0.935 | 1.000 | 0.995 | 1.000 | 0.975 |
| X | 2,823 | 0.872 | 0.065 | 1.000 | 0.868 | 1.000 | 0.960 |
| indole | 1,847 | 0.951 | 0.715 | 0.322 | 0.931 | 0.793 | 0.503 |
| PAINS | 1,643 | 0.773 | 0.336 | 0.492 | 0.590 | 0.471 | 0.512 |
| rings-count | 4,924 | 0.647 | 0.378 | 0.455 | 0.646 | 0.366 | 0.502 |
| rings-max | 277 | 0.630 | 0.724 | 0.444 | 0.672 | 0.645 | 0.516 |

## Per-task deviations from Table 15 (only PAINS and rings-max are tabulated in the paper)

| Task | Explainer | NE published | NE reproduced | NE deviation | SE published | SE reproduced | SE deviation |
|---|---|---|---|---|---|---|---|
| PAINS | Saliency | 0.39 | 0.457 | +0.067 | 0.79 | 0.773 | -0.017 |
| PAINS | Deconvolution | 0.81 | 0.803 | -0.007 | 0.44 | 0.336 | -0.104 |
| PAINS | InputXGradient | 0.44 | 0.407 | -0.033 | 0.72 | 0.492 | -0.228 |
| PAINS | GuidedBackprop | 0.32 | 0.298 | -0.022 | 0.79 | 0.590 | -0.200 |
| PAINS | IntegratedGradients | 0.07 | 0.367 | +0.297 | 0.69 | 0.471 | -0.219 |
| PAINS | PGMExplainer | 0.99 | 0.990 | -0.000 | 0.62 | 0.512 | -0.108 |
| rings-max | Saliency | 0.48 | 0.514 | +0.034 | 0.70 | 0.630 | -0.070 |
| rings-max | Deconvolution | 0.83 | 0.815 | -0.015 | 0.77 | 0.724 | -0.046 |
| rings-max | InputXGradient | 0.55 | 0.409 | -0.141 | 0.67 | 0.444 | -0.226 |
| rings-max | GuidedBackprop | 0.40 | 0.564 | +0.164 | 0.75 | 0.672 | -0.078 |
| rings-max | IntegratedGradients | 0.38 | 0.107 | -0.273 | 0.67 | 0.645 | -0.025 |
| rings-max | PGMExplainer | 0.98 | 0.993 | +0.013 | 0.59 | 0.516 | -0.074 |

## Checkpoint integrity

| Task | Weighted F1 stored | Weighted F1 recomputed | Identical across all explainer runs |
|---|---|---|---|
| B | 0.9997995493923203 | 0.9997995493923203 | yes |
| P | 1.0 | 1.0 | yes |
| X | 0.999599978909765 | 0.999599978909765 | yes |
| indole | 0.9822224913163367 | 0.9822224913163367 | yes |
| PAINS | 0.935814907769574 | 0.935814907769574 | yes |
| rings-count | 0.9990000947786116 | 0.9990000947786116 | yes |
| rings-max | 0.9466612975107986 | 0.9466612975107986 | yes |

## Hackathon falsification criterion

- PGMExplainer seven-task node NE: 0.9782 (criterion: falsified if below about 0.8) -> below 0.8: False
- PGMExplainer NE minus Saliency NE: 0.387 (criterion: falsified if within about 0.2)
- PGMExplainer NE minus IntegratedGradients NE: 0.565 (criterion: falsified if within about 0.2)
- PGMExplainer NE minus GuidedBackprop NE: 0.432 (criterion: falsified if within about 0.2)
- Falsification condition met: **False**

## Sensitivity to the feature-to-atom reduction (not the primary result)

| Explainer | Reduction | NE mean | NE deviation | SE mean | SE deviation |
|---|---|---|---|---|---|
| Saliency | signed_sum | 0.591 | +0.078 | 0.838 | -0.012 |
| Saliency | abs_of_sum | 0.591 | +0.078 | 0.838 | -0.012 |
| Saliency | sum_of_abs | 0.591 | +0.078 | 0.838 | -0.012 |
| Deconvolution | signed_sum | 0.766 | -0.022 | 0.556 | -0.254 |
| Deconvolution | abs_of_sum | 0.766 | -0.022 | 0.665 | -0.145 |
| Deconvolution | sum_of_abs | 0.767 | -0.021 | 0.664 | -0.146 |
| InputXGradient | signed_sum | 0.543 | +0.007 | 0.673 | -0.157 |
| InputXGradient | abs_of_sum | 0.464 | -0.072 | 0.811 | -0.019 |
| InputXGradient | sum_of_abs | 0.464 | -0.072 | 0.811 | -0.019 |
| GuidedBackprop | signed_sum | 0.546 | +0.138 | 0.814 | -0.056 |
| GuidedBackprop | abs_of_sum | 0.515 | +0.107 | 0.812 | -0.058 |
| GuidedBackprop | sum_of_abs | 0.554 | +0.146 | 0.827 | -0.043 |
| IntegratedGradients | signed_sum | 0.413 | +0.027 | 0.754 | -0.096 |
| IntegratedGradients | abs_of_sum | 0.524 | +0.138 | 0.846 | -0.004 |
| IntegratedGradients | sum_of_abs | 0.524 | +0.138 | 0.846 | -0.004 |

## PGMExplainer crash fix: 50-molecule comparison (matched per-graph seeds; not a reproduction result)

| Variant | NE (25 negatives) | SE (25 positives) | seconds per graph |
|---|---|---|---|
| clamp index (all n nodes are candidates; used for the full run) | 1.000 | 0.5164 | 0.35 |
| max_subgraph_size = n − 1 | 1.000 | 0.5171 | 0.34 |

## Runtime and memory (single-thread processes on a 4-core Intel Xeon 2.80 GHz)

| Explainer | Extraction wall-clock, sum over 7 tasks (s) | Slowest task (s) | Peak RSS (MB) |
|---|---|---|---|
| Saliency | 551 | 144 | 936 |
| Deconvolution | 554 | 122 | 936 |
| InputXGradient | 504 | 120 | 936 |
| GuidedBackprop | 495 | 146 | 935 |
| IntegratedGradients | 813 | 199 | 944 |
| PGMExplainer | 19653 | 3275 | 1015 |
