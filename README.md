# bxaic-repro-neurips2026

Independent reproduction of the node-explanation results in Table 4 of
**"B-XAIC Dataset: Benchmarking Explainable AI for Graph Neural Networks Using Chemical Data"**
(Proszewska, Danel, Antoszek, Rymarczyk; NeurIPS 2026 Evaluations & Datasets Track; arXiv:2505.22252v2),
prepared for the NeurIPS 2026 × ML Intern Reproduction Hackathon.

**Status: preliminary.** Not peer reviewed; one open clarification request with the original authors.

## Claim under test

From the hackathon claim record (`results/hackathon_claim_2505.22252.json`, source: Table 4, page 7):

> On B-XAIC with a trained GIN, node-level gradient-based explainers other than Deconvolution score low on null
> explanations (Saliency 0.51 ± 0.12, InputXGradient 0.54 ± 0.14, GuidedBackprop 0.41 ± 0.12,
> IntegratedGradients 0.39 ± 0.26, averaged over 7 tasks) while PGMExplainer scores 0.98 ± 0.02 and SubgraphX
> 0.94 ± 0.05, even though these gradient methods rank the true pattern well (SE 0.83-0.87); Deconvolution is the
> gradient-based exception (NE 0.79 ± 0.10).

Falsification criterion: Saliency, IntegratedGradients or GuidedBackprop reaches a task-averaged node NE within
about 0.2 of PGMExplainer, or PGMExplainer's node NE falls below about 0.8.

## Preliminary verdict

**The specified falsification criterion was not triggered. The central NE comparison is supported under the tested configuration, but the broader claim is only partially reproduced.**
PGMExplainer reaches NE 0.978 (published 0.979); Saliency, GuidedBackprop and IntegratedGradients reach 0.591,
0.546 and 0.413, which is 0.39 to 0.57 below PGMExplainer. Deconvolution is the gradient exception (0.766).

Three qualifications:

1. **Structural explanation scores agree most closely for Saliency (0.838 versus 0.85). GuidedBackprop reaches 0.814 versus 0.87; the other gradient methods show larger discrepancies.**
   With the authors' released evaluation script, InputXGradient gives SE 0.673, IntegratedGradients 0.754 and
   Deconvolution 0.556 (published 0.83, 0.85, 0.81).
2. **Individual gradient NE values differ from the paper** by up to +0.14 (GuidedBackprop) in the seven-task mean
   and by up to 0.30 on single tasks, although the explainers are deterministic.
3. **SubgraphX was not run**: its code is not in the released repository.

| Explainer | NE reproduced | NE published | SE reproduced | SE published |
|---|---|---|---|---|
| Saliency | 0.591 ± 0.123 | 0.513 ± 0.124 | 0.838 ± 0.145 | 0.85 ± 0.12 |
| Deconvolution | 0.766 ± 0.120 | 0.788 ± 0.100 | 0.556 ± 0.281 | 0.81 ± 0.09 |
| InputXGradient | 0.543 ± 0.135 | 0.536 ± 0.137 | 0.673 ± 0.287 | 0.83 ± 0.14 |
| GuidedBackprop | 0.546 ± 0.132 | 0.408 ± 0.121 | 0.814 ± 0.161 | 0.87 ± 0.09 |
| IntegratedGradients | 0.413 ± 0.249 | 0.386 ± 0.260 | 0.754 ± 0.247 | 0.85 ± 0.13 |
| PGMExplainer | 0.978 ± 0.015 | 0.979 ± 0.020 | 0.707 ± 0.230 | 0.76 ± 0.18 |

Mean ± standard deviation across the seven tasks (population SD for the reproduction). Full tables:
[`reports/RESULTS_TABLES.md`](reports/RESULTS_TABLES.md). Full report: [`reports/REPORT.md`](reports/REPORT.md).

![NE published vs reproduced](figures/fig1_ne_published_vs_reproduced.png)

## What was done

- Used the authors' seven released GIN checkpoints (split 0, seed 123). No model was trained. Each checkpoint's
  stored weighted F1 was reproduced exactly.
- Ran the authors' `extract_explanations.py` and `evaluate_explanations.py` at commit `69efcd7` for five
  gradient explainers and PGMExplainer on all 5,000 test molecules of each of the seven tasks (42 cells, 210,000
  explanations), CPU only.
- Preserved the primary evaluation methodology. Three documented compatibility changes and a reconstructed software environment were required.
- Added a sensitivity analysis of the feature-to-atom reduction (labelled as such, not a primary result).

## Deviations from the released code

| Change | File | Why | Affects results? |
|---|---|---|---|
| Drop `old=True` in `get_splits(...)` | `patches/bxaic-69efcd7-compat.patch` | The method takes no such argument (`TypeError`) | Exact F1 agreement supports compatibility; identical per-graph outputs are not independently established |
| Make the ProtGNN import optional | same patch | ProtGNN fails to import on PyG 2.5.3 and is unused for GIN | No |
| Clamp the `argpartition` index in PyG's `PGMExplainer` | `scripts/pgm_shim.py` (source form: `patches/pyg-2.5.3-pgm_explainer.patch`) | The authors' `max_subgraph_size = n_nodes` raises `kth out of bounds` in PyG 2.5.3 | Keeps all n nodes as candidates, as the setting intends; see report section 5 |
| Environment | `env/requirements.lock.txt` | Upstream `environment.yaml` is unsatisfiable (Python 3.8 with numpy 1.26) and omits PyG | Unknown: the authors' PyG version is not published |

## Reproduce

Requirements: Linux, `git`, `curl`, [`uv`](https://github.com/astral-sh/uv), 4 CPU cores, 4 GB RAM, about 2 GB disk.
No GPU. About 3 hours wall-clock in total.

```bash
scripts/setup_env.sh          # Python 3.10, torch 2.2.2+cpu, torch_geometric 2.5.3, captum 0.7.0
scripts/fetch_artifacts.sh    # upstream code + checkpoints + dataset at pinned revisions, checksum-verified
scripts/run_all.sh            # 35 gradient cells (~1 h) + 7 PGMExplainer cells (~2 h), then tables and figures
```

Single steps:

```bash
scripts/run_one.sh PAINS Saliency       # one gradient cell (about 2 minutes)
scripts/run_pgm_one.sh PAINS            # one PGMExplainer cell (about 50 minutes)
. venv/bin/activate
python scripts/aggregate.py             # results/results.csv, summary.csv, per_graph_scores.csv.gz
python scripts/sensitivity.py           # results/sensitivity_*.csv
python scripts/generate_figures.py      # figures/*.png|svg|pdf and figures/CAPTIONS.md
```

The gradient explainers are deterministic. PGMExplainer is stochastic (seed 123, set once per run by the
upstream script) and its per-graph outputs depend on the order of execution.

`scripts/` holds repository-relative versions of the scripts. The exact scripts that produced the committed
results, with their original absolute paths, are kept in `scripts/as_executed/`; the repository-relative
versions of `run_one.sh`, `run_pgm_one.sh`, `run_all.sh`, `setup_env.sh` and `fetch_artifacts.sh` have not
been re-executed end to end.

## Layout

```
README.md  LICENSE  THIRD_PARTY.md  CITATION.cff  AI_USAGE.md
env/         dependency locks (phase 2A, 2B, final)
patches/     compatibility patch for upstream; source form of the PGMExplainer fix
scripts/     environment, fetch, run, aggregate, sensitivity and figure scripts; as_executed/ originals
results/     results.csv, summary.csv, per-graph scores, sensitivity tables, PGM benchmark, reference values
figures/     eight figures as PNG (300 dpi), SVG and PDF, plus CAPTIONS.md
reports/     REPORT.md (all phases) and RESULTS_TABLES.md
logs/        one extraction and one evaluation log per cell, driver logs, crash evidence
manifests/   SHA-256 checksums of inputs, outputs and repository files; manifest of untracked artifacts
external/    (not tracked) upstream checkout, dataset and per-graph attribution masks
```

Not tracked in git: the dataset (188 MB), the upstream checkout and the per-graph attribution masks (about
1.2 GB, 42 files). `manifests/untracked_artifacts.tsv` lists every such file with size and SHA-256.

## Attribution, license and AI usage

- Upstream code (MIT) and data (CC-BY-SA-4.0) are fetched, not redistributed: see [`THIRD_PARTY.md`](THIRD_PARTY.md).
- Code in this repository: MIT ([`LICENSE`](LICENSE)).
- AI tools were used and are documented in [`AI_USAGE.md`](AI_USAGE.md).
- Citation: [`CITATION.cff`](CITATION.cff). Please cite the original paper.
