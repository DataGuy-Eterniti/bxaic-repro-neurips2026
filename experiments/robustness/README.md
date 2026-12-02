# B-XAIC Phase 4 extension: robustness of the null-explanation metric

Independent extension of the `bxaic-repro-neurips2026` reproduction. It reuses the saved attribution masks and adds
nothing to, and changes nothing in, the Phase 1-3 artifacts.

- Findings, methods, limitations: [`FINDINGS.md`](FINDINGS.md)
- Figures and captions: `figures/` (PNG 300 dpi, SVG, PDF; `figures/CAPTIONS.md`)
- Machine-readable results: `results/`
- Logs: `logs/`; checksums: `manifests/`

## Reproduce

Needs the Phase 3 environment (`env/requirements.lock.txt` of the reproduction), the upstream checkout with the 42
mask files in `out/`, and the reproduction's `results/per_graph_scores.csv.gz`.

```bash
export BXAIC_UPSTREAM=/path/to/external/B-XAIC      # contains out/*.pt and data/
export BXAIC_PHASE3=/path/to/bxaic-repro-neurips2026
cd scripts
python p4_build.py      # ~1 min: compact per-atom arrays (cache/atoms.npz, 33 MB, not shipped) + molecule descriptors
python p4_analyze.py    # ~4 min: all analyses -> results/
python p4_figures.py    # ~10 s: figures/
```

All seeds are fixed in the scripts (controls: seeds 0-9; bootstrap: 20261202).

## Results files

| File | Content |
|---|---|
| `validation.json` | Agreement of the re-implemented NE and SE with the authors' evaluator output |
| `controls_by_task.csv`, `controls_summary.csv` | Synthetic controls and within-molecule shuffles |
| `per_graph_diagnostics.csv.gz` | 210,000 rows: score, IQR, constant flag, zero fraction, outliers, U, cancellation, ties |
| `cell_diagnostics.csv` | Per task-explainer summaries of the above |
| `size_bins.csv`, `size_logit.csv` | NE by size quintile; logistic slopes |
| `composition_logit.csv`, `composition_strata.csv` | Adjusted and stratified composition associations |
| `pgm_structure.csv`, `pgm_by_pattern_size.csv` | SE structure for every explainer (PGMExplainer discussed in the findings) |
| `uniformity_cells.csv` | NE, SE and U per cell and control |
| `bootstrap_task_means.csv` | Seven-task means and gaps to PGMExplainer with 95% intervals |
| `molecule_descriptors.csv` | Descriptors of the 5,000 test molecules (derived from B-XAIC, CC-BY-SA-4.0) |
| `summary.json` | Bin definitions, correlations, bookkeeping |

AI usage: analysis scripts, figures and text were produced by the Lor research agent under the author's instructions,
as for the reproduction; no other coding agent was used. Dataset and paper: Proszewska et al., arXiv:2505.22252
(data CC-BY-SA-4.0).
