# Cross-Environment Reproducibility and Robustness

## Molecular AI Dynamics and Attribution Uniformity Evaluation

Research milestone: Phase 5

## Executive summary

We reproduced six explanation methods across seven molecular prediction tasks using pretrained GIN checkpoints and the same 5,000-molecule test split in Lor and Modal.

The principal experimental matrices contain 420,000 explanation evaluations in total, with an additional 10,000 targeted repeat evaluations for artifact recovery.

These evaluations do not represent independent unique molecules or independently trained models.

## Cross-environment aggregate comparison

| Metric | NE | SE |
|---|---:|---:|
| Lor mean | 0.63966232 | 0.72377969 |
| Modal mean | 0.63965714 | 0.72391667 |
| Mean absolute error | 0.00017561 | 0.00021696 |
| RMSE | 0.00045275 | 0.00072299 |
| Maximum absolute difference | 0.00191319 | 0.00369051 |

Four-decimal aggregate agreement: 70/84.

## Per-molecule validation

- Experimental artifact checksums verified: 84/84.
- Compared records: 210,000.
- Within six-decimal reporting tolerance: 206,282 (98.2295%).
- Outside tolerance: 3,718.
- Metadata mismatches: 0.
- Prediction mismatches: 0.
- Weighted F1 checks: 42.
- Maximum cross-environment F1 difference: 0.0.

Weighted F1 was independently recomputed from stored predictions; no fresh checkpoint inference was performed.

## Independent evaluator verification

- NE records: 136,428.
- NE mismatches: 0.
- SE records: 73,572.
- Maximum SE evaluator error: 2.979333769e-08.

## Method-specific numerical discrepancies

| Explainer | NE outside tolerance | SE outside tolerance |
|---|---:|---:|
| Saliency | 0 | 8 |
| Deconvolution | 79 | 3601 |
| InputXGradient | 0 | 10 |
| GuidedBackprop | 0 | 8 |
| IntegratedGradients | 0 | 12 |
| PGMExplainer | 0 | 0 |

Deconvolution accounts for 3,680 of 3,718 discrepancies (98.98%).

The causal mechanism of this method-specific numerical sensitivity has not been established.

## Attribution uniformity

The diagnostic is defined as U = exp(H(p))/n, where p is the normalized absolute atom attribution vector.

This is an effective-fraction uniformity measure, not a novel entropy formula or a direct faithfulness metric.

| Explainer | Paired records | MAE | Maximum difference |
|---|---:|---:|---:|
| Saliency | 35000 | 2.2857143e-09 | 1e-05 |
| Deconvolution | 35000 | 2.8571429e-09 | 1e-05 |
| InputXGradient | 35000 | 1.2285714e-08 | 1e-05 |
| GuidedBackprop | 35000 | 8.8571429e-09 | 1e-05 |
| IntegratedGradients | 35000 | 1.1428571e-09 | 1e-05 |
| PGMExplainer | 35000 | 8.0171429e-07 | 0.02806 |

## Robustness observations

- Shuffled NE records checked: 136,428.
- NE scores changed by shuffling: 0.
- All-explainer Spearman rho: 0.007536.
- Gradient-only Spearman rho: 0.599720.
- Correlations are exploratory because cells share tasks, molecules and methods.

The synthetic controls and permutation invariance demonstrate limitations of interpreting NE alone as evidence of explanation faithfulness.

## PGMExplainer uniformity differences

Records differing at exported uniformity precision: 1.

See the machine-readable outlier report under modal_app/results/phase5f/pgm_uniformity_outliers.json.

## Limitations

- Six of the original paper's explanation methods were tested.
- One pretrained checkpoint per task and one test split.
- No independent model retraining or new biological dataset.
- Lor per-graph scores were exported to six decimal places.
- Uniformity diagnostics were exported to five decimal places.
- Exact cross-environment tensor identity is not established.
- Available Lor metadata does not contain full graph fingerprints.
- Descriptive agreement is not formal statistical equivalence.
- The Deconvolution discrepancy mechanism remains unresolved.
- Molecular composition associations are not causal effects.
- The findings do not establish clinical utility.

## Scientific verdict

Strong numerical reproducibility of the selected experimental matrix, with method-specific deviations and replicated limitations of the null-explanation criterion.

The central tested PGMExplainer comparison is supported under the reproduced configuration. Broader reproduction of the original paper remains partial.

## Research provenance

Original paper: arXiv:2505.22252v2.

See the repository's original source manifests, THIRD_PARTY.md, CITATION.cff and AI_USAGE.md.

This report is an unpublished research artifact. It has not been peer reviewed.
