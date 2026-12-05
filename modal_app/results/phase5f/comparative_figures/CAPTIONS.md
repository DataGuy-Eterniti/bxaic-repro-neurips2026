# Phase 5F-D: Comparative Robustness Figures

Molecular AI Dynamics and Attribution Uniformity Evaluation

## p5_fig29_control_agreement

![p5_fig29_control_agreement](p5_fig29_control_agreement.png)

Synthetic attribution controls averaged over seven tasks in both environments. Identical seeded controls test computational consistency, not independent biological generalization.

[SVG](p5_fig29_control_agreement.svg) | [PDF](p5_fig29_control_agreement.pdf)

## p5_fig30_size_profiles

![p5_fig30_size_profiles](p5_fig30_size_profiles.png)

NE profiles across molecular size bins. Task-bin combinations with fewer than 20 eligible molecules are excluded, following the original robustness visualization convention.

[SVG](p5_fig30_size_profiles.svg) | [PDF](p5_fig30_size_profiles.pdf)

## p5_fig31_uniformity_density

![p5_fig31_uniformity_density](p5_fig31_uniformity_density.png)

Paired per-molecule attribution uniformity across environments. Hexbin colors indicate observation density. Undefined uniformity values are excluded. Input diagnostic values are rounded to five decimals.

[SVG](p5_fig31_uniformity_density.svg) | [PDF](p5_fig31_uniformity_density.pdf)

## p5_fig32_composition_forest

![p5_fig32_composition_forest](p5_fig32_composition_forest.png)

Adjusted odds ratios for passing NE per standard deviation increase in each molecular descriptor. Intervals are based on molecule-clustered standard errors. These are exploratory associations.

[SVG](p5_fig32_composition_forest.svg) | [PDF](p5_fig32_composition_forest.pdf)

## p5_fig33_pgm_pattern_sensitivity

![p5_fig33_pgm_pattern_sensitivity](p5_fig33_pgm_pattern_sensitivity.png)

PGMExplainer SE stratified by ground-truth pattern size. Intervals reproduce the original descriptive normal-approximation intervals. Strata with fewer than 20 molecules are not reported.

[SVG](p5_fig33_pgm_pattern_sensitivity.svg) | [PDF](p5_fig33_pgm_pattern_sensitivity.pdf)

## p5_fig34_graph_discrepancies

![p5_fig34_graph_discrepancies](p5_fig34_graph_discrepancies.png)

Proportion of molecular scores outside the Lor six-decimal reporting tolerance, separated by explainer and metric. This is not an assessment of biological significance.

[SVG](p5_fig34_graph_discrepancies.svg) | [PDF](p5_fig34_graph_discrepancies.pdf)

## p5_fig35_bootstrap_comparison

![p5_fig35_bootstrap_comparison](p5_fig35_bootstrap_comparison.png)

Seven-task mean estimates with percentile intervals from 2,000 molecule-cluster bootstrap resamples. Overlapping intervals do not establish statistical equivalence between environments.

[SVG](p5_fig35_bootstrap_comparison.svg) | [PDF](p5_fig35_bootstrap_comparison.pdf)
