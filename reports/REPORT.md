# Reproduction report: B-XAIC Table 4, node explanations

Paper: arXiv:2505.22252v2 (5 Nov 2026). Code: `mproszewska/B-XAIC` @ `69efcd7`. Data: HF `mproszewska/B-XAIC` @ `2d7381c`.
All runs: CPU only, 1-2 December 2026 (UTC), one sandbox (4-core Intel Xeon 2.80 GHz, 15 GB RAM). No model was trained.
Number tables are in `RESULTS_TABLES.md`; this file explains them.

## 1. Preliminary verdict

The official falsification criterion is **not met**: PGMExplainer's seven-task node NE is 0.978 (not below 0.8), and
Saliency, GuidedBackprop and IntegratedGradients are 0.387, 0.432 and 0.565 below it (not within 0.2). The central claim,
that gradient explainers other than Deconvolution leave outlier attributions on pattern-free molecules while PGMExplainer
does not, is therefore supported. The gap also holds under both alternative reductions in section 6 (smallest gap 0.387).

Not supported as stated: the clause that these gradient methods reach SE 0.83-0.87. With the released evaluator only
Saliency (0.838) and GuidedBackprop (0.814) are near that range. SubgraphX, also named in the claim, could not be run.

This verdict is preliminary: it rests on one checkpoint per task (as in the paper), on a PyG version the authors have
not confirmed, and on explainer settings that are documented only for Saliency.

## 2. Phase 1: what the paper and repository specify

- Seven tasks: B, P, X, indole, PAINS, rings-count, rings-max. Five predefined 40,000/5,000/5,000 splits.
- GIN: PyG `GIN(11, 32, num_layers=3, out_channels=32, norm="batch_norm")`, sum pooling, linear head. Released
  checkpoints: `models_weights/<task>_0_GIN.pt` (split 0, seed 123).
- NE: 1 if a pattern-free molecule's atom attributions have no Tukey 1.5×IQR outlier, else 0. SE: per-molecule AUROC
  against ground-truth atoms. Atom score = signed sum of the 11 feature attributions (`evaluate_explanations.py`).
- Table 4 reports the mean ± SD across the seven tasks (Table 10 gives the same NE values to three decimals).
- Not released: explainer settings other than the README's Saliency example, the aggregation script, the PyG version,
  and code for FlowX, SubgraphX, GraphSHAP-IQ, DnX and FastDnX.

## 3. Phase 2A: smoke test (PAINS × Saliency)

Weighted F1 0.935814907769574, identical to the checkpoint. NE 0.4570 (Table 15: 0.39), SE 0.7727 (Table 15: 0.79).
Extraction 55 s, evaluation 55 s, peak 935 MB. Accepted as a pipeline test, not an exact numerical match.

## 4. Phase 2B: five gradient explainers × seven tasks

Configuration for all 35 cells: `--explanation_type phenomenon --node_mask_type attributes --edge_mask_type none`,
seed 123, trials 1, batch size 32. No failures, no NaN masks. All seven F1 values match the checkpoints exactly.

- NE means agree with Table 10 within 0.03 for Deconvolution, InputXGradient and IntegratedGradients; Saliency is +0.078
  and GuidedBackprop +0.138.
- SE means agree with Table 4 for Saliency (−0.012) and roughly for GuidedBackprop (−0.056); IntegratedGradients is
  −0.096, InputXGradient −0.157 and Deconvolution −0.254.
- Per-task deviations from Table 15 are larger (up to +0.297 for IntegratedGradients NE on PAINS and −0.273 on
  rings-max), so part of the agreement in the means is cancellation across tasks.
- Several SE cells are far below 0.5 (Deconvolution on X: 0.065; InputXGradient on indole: 0.322): the pattern atoms
  receive the most negative signed scores and are ranked last.

## 5. Phase 3: PGMExplainer

**Crash.** The authors' call `PGMExplainer(perturbation_mode="zero", num_samples=100, max_subgraph_size=n_nodes)` fails
on the first molecule in PyG 2.5.3: `ValueError: kth(=22) out of bounds (22)` (`logs/pgm_bench_asis_FAILED.log`).

**Cause.** `pgm_explainer.py:224` selects round-one candidates with
`np.argpartition(p_values, self.max_subgraph_size)[0:self.max_subgraph_size]`. `argpartition` needs `kth < len`, so
`max_subgraph_size == n_nodes` is out of bounds even though the slice would simply return every node.

**Fix used.** Clamp `kth` to `len - 1` (`scripts/pgm_shim.py`, applied at run time; site-packages untouched). The
candidate set is then all n nodes, which is what the authors' setting asks for. All other settings are the authors':
100 perturbation samples, zero perturbation, phenomenon explanations, `node_mask_type=object`, atom score
`1 - pgm_stats`.

**Comparison with the earlier `n − 1` workaround** on the 50-molecule PAINS benchmark with matched per-graph seeds:
NE 1.000 for both; SE 0.5164 (clamp) against 0.5171 (n − 1). Individual masks differ on every molecule because the two
variants consume the random stream differently, so the comparison is statistical, not per-atom. The clamp was chosen
because it preserves the full candidate set; the benchmark is not a reproduction result.

**Full run** (7 tasks, 35,000 molecules, via the authors' unmodified `extract_explanations.py` PGMExplainer branch):

| Task | NE (n) | SE (n) |
|---|---|---|
| B | 0.971 (4,891) | 0.984 (109) |
| P | 0.984 (4,361) | 0.975 (639) |
| X | 0.991 (2,177) | 0.960 (2,823) |
| indole | 0.971 (3,153) | 0.503 (1,847) |
| PAINS | 0.990 (3,357) | 0.512 (1,643) |
| rings-count | 0.947 (76) | 0.503 (4,924) |
| rings-max | 0.993 (4,723) | 0.516 (277) |
| **Mean ± SD** | **0.978 ± 0.015** (published 0.979 ± 0.020) | **0.707 ± 0.230** (published 0.76 ± 0.18) |

Table 15 comparison: PAINS NE 0.99 published against 0.990, SE 0.62 against 0.512; rings-max NE 0.98 against 0.993,
SE 0.59 against 0.516. PGMExplainer's SE is at chance on the four multi-atom tasks. No failures, no NaN masks; F1
matches for all seven tasks. Runtime: 5.5 CPU-hours in total (36 to 55 minutes per task), 1 h 55 min elapsed with four
processes, peak 1,015 MB.

## 6. Phase 3: why do some gradient scores differ? (sensitivity analysis)

The saved masks were re-scored under three reductions of the atoms × 11 feature matrix. The signed sum is the authors'
evaluator and remains the primary result.

| Explainer | Reduction | NE mean (published) | SE mean (published) |
|---|---|---|---|
| Saliency | all three identical | 0.591 (0.513) | 0.838 (0.85) |
| Deconvolution | signed sum | 0.766 (0.788) | 0.556 (0.81) |
| Deconvolution | absolute (either) | 0.766 to 0.767 | 0.664 to 0.665 |
| InputXGradient | signed sum | 0.543 (0.536) | 0.673 (0.83) |
| InputXGradient | absolute (either) | 0.464 | 0.811 |
| GuidedBackprop | signed sum | 0.546 (0.408) | 0.814 (0.87) |
| GuidedBackprop | abs of sum / sum of abs | 0.515 / 0.554 | 0.812 / 0.827 |
| IntegratedGradients | signed sum | 0.413 (0.386) | 0.754 (0.85) |
| IntegratedGradients | absolute (either) | 0.524 | 0.846 |

- Taking absolute values brings InputXGradient and IntegratedGradients SE to within 0.02 of the paper, but moves their
  NE away from it (−0.072 and +0.138). The signed sum matches their NE and not their SE.
- Deconvolution SE stays 0.15 below the paper under every reduction; Saliency and GuidedBackprop NE stay above it.
- No single reduction reproduces both columns for all five explainers. The reduction explains part of the SE gap and
  none of the Saliency and GuidedBackprop NE gap. The remaining cause is not identified; candidates are a different
  PyG or Captum version, different mask or explanation types, or an evaluator that differs from the released one.

## 7. Unresolved issues

1. Explainer settings and PyG version behind Tables 4, 10 and 15 are unpublished (clarification requested upstream by
   the author of this repository).
2. The released PGMExplainer call cannot run on PyG 2.5.3 without the index clamp.
3. Gradient NE for Saliency and GuidedBackprop, and SE for Deconvolution, are not reproduced by any tested reduction.
4. SubgraphX, FlowX, GraphSHAP-IQ, DnX and FastDnX have no runnable released code.
5. One checkpoint per task: the ± is variation across tasks, not across seeds or splits.
6. The paper's SD convention (population or sample) is not stated; both are in `results/summary.csv`.
7. rings-count NE rests on 76 molecules.

## 8. Resource usage

| Phase | Work | CPU time | Elapsed | Peak memory |
|---|---|---|---|---|
| 2A | 1 cell | about 2 min | about 2 min | 935 MB |
| 2B | 34 cells + 50-molecule PGM benchmark | about 1.5 h | about 40 min | 944 MB |
| 3 | 7 PGMExplainer cells, comparison, sensitivity, figures | about 5.8 h | about 2 h | 1,015 MB |

No GPU, no Modal job and no paid compute were used. Software versions: `env/requirements.lock.txt`.
