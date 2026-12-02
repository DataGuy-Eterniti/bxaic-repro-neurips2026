# Phase 4: robustness of the B-XAIC null-explanation (NE) metric

Independent extension, separate from the reproduction (Phases 1-3). It re-analyses the saved attribution masks of the
42 task-explainer cells (7 tasks × 6 explainers, 5,000 split-0 test molecules each, GIN checkpoints of the original
authors). No explainer was re-run, no model was trained, and no Phase 3 file was changed. Date: 2 December 2026.

All numbers below are in `results/`; figures and captions are in `figures/`.

## 1. Headline findings

1. **NE does not measure informativeness, by construction.** It depends only on the multiset of atom scores: shuffling an
   explainer's scores within each molecule left NE unchanged on all 136,428 pattern-free molecule-cells, while SE fell to
   0.50 for every explainer. All-zero and constant masks score NE = 1.000; bounded IID-uniform noise scores 0.982.
2. **PGMExplainer's NE is indistinguishable from bounded uniform noise.** Its seven-task NE is 0.978; IID uniform noise on
   the same molecules gives 0.982, and the two have the same size profile (by size quintile: 0.955, 0.985, 0.991, 0.991,
   0.997 against 0.961, 0.985, 0.991, 0.996, 0.998). On the four multi-atom tasks its SE is 0.50-0.52, so those cells
   sit where an uninformative uniform-noise explainer sits.
3. **Gradient explainers score at or below IID Gaussian noise (0.656).** Saliency 0.591, InputXGradient 0.543,
   GuidedBackprop 0.546, IntegratedGradients 0.413; only Deconvolution (0.766) is above it.
4. **The reproduction's gap is statistically solid but its interpretation changes.** PGMExplainer minus Saliency NE is
   0.387 (95% CI 0.369 to 0.404, molecule-cluster bootstrap), so the hackathon criterion is still not met. Findings 1-3
   mean the gap shows a difference in the shape of the score distribution (tailed against bounded), which is not by
   itself evidence that PGMExplainer explains absence better.
5. **NE falls with molecular size for three gradient explainers and for Gaussian noise, and rises for PGMExplainer and
   uniform noise.**

Findings 1 and the control values are exact computations on the full test set. Findings 2-5 are observational; the
uniform-noise correspondence in finding 2 is a consistency, not a demonstrated mechanism.

## 2. Methods

**Data.** Atom scores are taken exactly as the authors' evaluator forms them (`nan_to_num`, signed sum over the 11
features; one score per atom for PGMExplainer), in their native dtype. The same 5,000 molecules appear in every task
and cell, in the same order, so cells are paired at molecule level.

**Metrics.** NE and its eligibility rule (`gt.min() == gt.max()`) use the same operations as the authors'
`no_outliers` (`torch.quantile`, 1.5 × IQR, strict inequalities). SE uses a rank-based AUROC. Both were validated
against the Phase 3 scores written by the authors' script: 0 of 136,428 NE values differ and the largest SE difference
is 5 × 10⁻⁷ (rounding of the stored values) over 73,572 values (`results/validation.json`).

**Controls.** For each molecule, a synthetic score vector of the same length: all-zero; constant (all ones); IID
N(0,1); IID U(0,1); sparse (each atom non-zero with probability 0.1, non-zero values U(0,1)); single atom (one random
atom set to 1); and a within-molecule permutation of each explainer's real scores. Stochastic controls use seeds 0-9.

**Statistics.** Proportions: Wilson 95% intervals. Seven-task means and paired gaps: bootstrap over molecules (2,000
resamples; a molecule's scores in all tasks and explainers are resampled together, which respects repeated molecules).
Size and composition: logistic regression with task fixed effects and molecule-clustered standard errors; per-cell
logistic slopes with Benjamini-Hochberg correction over the 42 cells; composition tests corrected over 30 tests.

**Uniformity diagnostic (new, not part of B-XAIC).** For atom scores a₁..aₙ, with pᵢ = |aᵢ| / Σ|a|,
U = exp(−Σ pᵢ ln pᵢ) / n, the effective fraction of atoms that share the absolute attribution mass. U = 1 for a
constant mask and 1/n for a single atom; it is invariant to rescaling and to sign, not to adding a constant. For an
all-zero mask U is defined as undefined (NaN) and reported as a separate count, never as "uniform".

## 3. Controls: why each passes or fails NE

| Control | NE (7-task mean) | SE | U | Why |
|---|---|---|---|---|
| All-zero | 1.000 | 0.500 | undefined | Q1 = Q3 = 0, both fences are 0, no value is strictly outside |
| Constant | 1.000 | 0.500 | 1.000 | Same: zero IQR and no deviating value. Affine invariance makes it equivalent to all-zero |
| IID uniform | 0.982 | 0.496 | 0.828 | Fences lie about 0.5 range-widths outside the quartiles, beyond the bounded support, so outliers need an unusually small sample IQR |
| IID Gaussian | 0.656 | 0.500 | 0.761 | Unbounded tails: a normal sample has a small per-atom chance of crossing the fences, so P(no outlier) falls as n grows |
| Sparse (10%) | 0.076 | 0.501 | 0.093 | With fewer than a quarter of atoms non-zero, Q1 = Q3 = 0, so any non-zero atom is an outlier; it passes almost only when no atom is drawn |
| Single atom | 0.000 | 0.500 | 0.038 | Zero IQR with one deviating atom always fails for n ≥ 4 (the smallest test molecule has 7 atoms) |
| Shuffled explainer scores | identical to the explainer | 0.499 to 0.502 | identical | NE is permutation invariant; position information is destroyed, so SE is chance |

Seed-to-seed SD of a task-level NE mean is at most 0.038. **Uniform against informative:**
a uniform explanation (constant, all-zero, uniform noise) passes NE and has SE = 0.5; NE alone cannot tell it from an
explainer that is correctly silent on pattern-free molecules. Only the pair (NE, SE) can, and only on tasks where SE is
well above 0.5.

## 4. Molecular size

Pooled over tasks with task fixed effects (22,738 molecule-task pairs), odds ratio of passing NE per 10 extra atoms:

| Explainer | Odds ratio | 95% CI |
|---|---|---|
| Saliency | 0.93 | 0.91 to 0.95 |
| Deconvolution | 1.06 | 1.03 to 1.09 |
| InputXGradient | 0.89 | 0.86 to 0.92 |
| GuidedBackprop | 0.76 | 0.72 to 0.80 |
| IntegratedGradients | 1.01 | 1.00 to 1.02 |
| PGMExplainer | 3.90 | 2.99 to 5.09 |
| IID Gaussian control | 0.92 | 0.89 to 0.94 |

Per cell, 22 of 42 slopes are negative and 15 positive at BH q < 0.05; the positive ones are mostly Deconvolution and
PGMExplainer. Task-averaged NE by size quintile (7-23, 24-27, 28-32, 33-38, 39+ atoms): Saliency 0.70 → 0.45,
GuidedBackprop 0.65 → 0.34, InputXGradient 0.62 → 0.39, IntegratedGradients 0.48 → 0.32, Deconvolution about 0.80
throughout, PGMExplainer 0.96 → 1.00, Gaussian control 0.70 → 0.58. Size is correlated with ring count (r = 0.66), so
these are associations, not effects of size.

## 5. Attribution-distribution diagnostics

- **Zero IQR is rare**: 5 of 22,738 pattern-free molecule-task pairs for each gradient explainer (all in rings-count,
  where they are 1.3% of 76 molecules), none for PGMExplainer. All of them fail NE.
- **No constant or all-zero mask occurs** in any of the 210,000 explanations. So the metric never passed a literally
  constant explanation here: the theoretical loophole in section 3 is not what produces the observed scores.
- **Exact zeros**: none for gradient explainers; 15-24% of atoms for PGMExplainer (p-value of 1).
- **Signed cancellation** (share of absolute feature attribution cancelled by the signed sum): 0 for Saliency,
  InputXGradient and IntegratedGradients; 0.44 on average for Deconvolution and 0.43 for GuidedBackprop. This matches
  the Phase 3 result that only these two change under absolute-value reductions for NE.
- **Failing molecules have few outliers**: on average 1.8 (PGMExplainer) to 3.5 (IntegratedGradients) atoms.

## 6. Molecular composition (exploratory)

Adjusted odds ratios per +1 SD, task fixed effects, molecule-clustered SE, BH over 30 tests (`composition_logit.csv`):

- **Heteroatom fraction**: associated with higher NE for all five gradient explainers (OR 1.05 to 1.94) and lower NE
  for PGMExplainer (0.84, CI 0.75 to 0.94).
- **Distinct elements**: lower NE for all gradient explainers (OR 0.62 to 0.91), higher for PGMExplainer (1.17).
- **Atom count**, adjusted: GuidedBackprop 0.34 (0.29 to 0.40); PGMExplainer 27.9 (8.8 to 88), imprecise because it
  fails so rarely; Deconvolution and IntegratedGradients not distinguishable from 1.
- **Ring count**: mixed sign (Saliency 0.77, Deconvolution 1.58, GuidedBackprop 1.37, PGMExplainer not significant).

Descriptors are collinear and NE eligibility depends on task labels that are themselves structural, so signs can
reflect confounding. I had guessed in Phase 1 that heteroatoms would lower gradient NE by standing out against
carbons; the adjusted heteroatom-fraction association is in the opposite direction.

## 7. PGMExplainer structural performance

| Task | SE | Median pattern size | Share of atoms in pattern | Top-scored atom is in pattern |
|---|---|---|---|---|
| B | 0.984 | 1 | 0.04 | 0.90 |
| P | 0.975 | 1 | 0.04 | 0.91 |
| X | 0.960 | 1 | 0.06 | 0.89 |
| indole | 0.503 | 9 | 0.31 | 0.33 |
| PAINS | 0.512 | 9 | 0.34 | 0.35 |
| rings-count | 0.502 | 20 | 0.64 | 0.64 |
| rings-max | 0.516 | 9 | 0.27 | 0.32 |

- **Pattern size tracks the split.** Within X, SE is 0.99 for one pattern atom (n = 1,619), 0.93 for 2-5 (n = 1,145)
  and 0.52 for 6-10 (n = 57). For every stratum with six or more pattern atoms, in every task, SE is 0.49 to 0.53.
- **Pattern size is not the whole story.** PAINS patterns of 2-5 atoms score 0.55 (n = 132) against 0.93 for X at the
  same size, so the kind of pattern matters too. X patterns are several individually sufficient atoms; the others are
  joint substructures. Whether that is the reason was not tested.
- **On the four multi-atom tasks the top-scored atom is in the pattern at the base rate** (0.33 against 0.31, 0.35
  against 0.34, 0.64 against 0.64, 0.32 against 0.27), as a random choice would be.
- **Negative results**: ties, constant masks and sparsity do not explain it. No mask is constant, fewer than 1% of SE
  values are exactly 0.5, and the share of distinct values (0.58 to 0.73) and of exact zeros (0.17 to 0.24) is similar
  in both task groups.

## 8. Uniformity diagnostic U against the original NE

- **Controls**: constant 1.000, IID uniform 0.828, IID Gaussian 0.761, sparse 0.093, single atom 0.038, all-zero
  undefined. Unlike NE, U ranks uniform noise and Gaussian noise close together and below a constant mask.
- **Explainers** (mean U on pattern-free / pattern-containing molecules): Saliency 0.88 / 0.77, Deconvolution
  0.95 / 0.95, InputXGradient 0.75 / 0.56, GuidedBackprop 0.74 / 0.59, IntegratedGradients 0.86 / 0.65, PGMExplainer
  0.67 / 0.66. Four gradient explainers concentrate attribution more when a pattern is present; Deconvolution and
  PGMExplainer do not.
- **Agreement with NE**: over the 35 gradient cells, Spearman ρ = 0.60; over all 42 cells ρ = 0.01, because
  PGMExplainer has the highest NE and the lowest U. Within a cell, U predicts which molecules pass NE only weakly
  (AUROC 0.34 to 0.68).
- **Scope**: U measures concentration of attribution mass. A high U does not show that an explanation is faithful, and
  a constant mask maximises it.

## 9. Limitations

- One GIN checkpoint per task and one split; six explainers; node explanations only.
- All explainer outputs come from the Phase 3 environment (PyG 2.5.3, an index clamp for PGMExplainer), which the
  original authors have not confirmed.
- Controls are synthetic distributions I chose; other noise families would give other NE values.
- Size and composition analyses are observational, with collinear descriptors and label-dependent eligibility.
- rings-count has only 76 pattern-free test molecules.
- Many tests were run. Multiple-comparison correction is applied within each family, not across the whole phase, so
  sections 4, 6, 7 and 8 should be read as exploratory.
- The PGMExplainer and uniform-noise correspondence was not tested by intervention (for example by changing its
  perturbation count), so no mechanism is claimed.

## 10. Resource usage

CPU only, one process. Extraction 64 s, analysis 248 s, figures 8 s; each was run twice because the first extraction
cast float64 masks to float32 and was superseded (see `logs/`). Total about 11 CPU-minutes, peak memory 562 MB.
