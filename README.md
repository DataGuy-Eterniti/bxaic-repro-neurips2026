<!-- BXAIC-STYLE-V1 -->

<div align="center">

# 🧬 B-XAIC Reproduction

### Molecular AI Dynamics and Attribution Uniformity Evaluation

**A Reproducibility and Robustness Study of Molecular Graph Neural Networks**

Independent research for the NeurIPS 2026 × ML Intern Reproduction Hackathon.

<br/>

[![NeurIPS](https://img.shields.io/badge/NeurIPS-2026-6245AD?style=for-the-badge)](https://neurips.cc/)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.5.3-3C2179?style=for-the-badge&logo=pyg&logoColor=white)](https://pyg.org/)

[![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-167E75?style=for-the-badge)](https://www.rdkit.org/)
[![Captum](https://img.shields.io/badge/Captum-Explainable_AI-EE4C2C?style=for-the-badge)](https://captum.ai/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Research-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)

[![Experiments](https://img.shields.io/badge/Experiments-42%2F42-success?style=flat-square)](#-research-at-a-glance)
[![Evaluations](https://img.shields.io/badge/Evaluations-210%2C000-blue?style=flat-square)](#-research-at-a-glance)
[![Compute](https://img.shields.io/badge/Compute-CPU_Only-success?style=flat-square)](#reproduce)
[![License](https://img.shields.io/badge/Code_License-MIT-yellow?style=flat-square)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Preliminary-orange?style=flat-square)](#preliminary-verdict)

<br/>

[![Read Paper](https://img.shields.io/badge/Read_Original_Paper-arXiv-B31B1B?style=for-the-badge&logo=arxiv)](https://arxiv.org/abs/2505.22252v2)
[![Research Report](https://img.shields.io/badge/Research_Report-View_Results-2563EB?style=for-the-badge)](reports/REPORT.md)
[![Dataset](https://img.shields.io/badge/Original_Dataset-B--XAIC-FFD21E?style=for-the-badge&logo=huggingface)](https://huggingface.co/datasets/mproszewska/B-XAIC)

</div>

---

## 📑 Table of Contents

- [Research at a Glance](#-research-at-a-glance)
- [Research Overview](#-research-overview)
- [Research Architecture](#-research-architecture)
- [Scientific Figure Gallery](#-scientific-figure-gallery)
- [Claim Under Test](#claim-under-test)
- [Preliminary Verdict](#preliminary-verdict)
- [Experimental Methodology](#what-was-done)
- [Compatibility Changes](#deviations-from-the-released-code)
- [Reproduce the Experiments](#reproduce)
- [Repository Structure](#layout)
- [Research Roadmap](#-research-roadmap)
- [Attribution and Licensing](#attribution-license-and-ai-usage)
- [Author](#-author)

---

## 📊 Research at a Glance

<div align="center">

| Molecular Tasks | Explainers | Graph Evaluations | Scientific Figures |
| :---: | :---: | :---: | :---: |
| **7** | **6** | **210,000** | **15** |
| 5,000 test graphs/task | 42 experiment cells | No retraining | 45 exported files |

| Published PGM NE | Reproduced PGM NE | Checkpoint F1 Agreement |
| :---: | :---: | :---: |
| **0.979** | **0.978** | **7 / 7** |

</div>

> **Research status:** The specified falsification criterion was not
> triggered. The central null-explanation comparison is supported
> under the tested configuration, while the broader claim is only
> partially reproduced.

---

## 🔬 Research Overview

This project investigates reproducibility and reliability in molecular
graph neural network explanations using the B-XAIC benchmark.

It examines two complementary dimensions of explainable AI:

| Evaluation | Description |
|---|---|
| **Null Explanation (NE)** | Evaluates attribution uniformity on graphs with constant ground-truth explanations. |
| **Structural Explanation (SE)** | Evaluates how well atom attribution scores rank the true molecular pattern. |

### Research contributions

- Reproduction of six node-level explainers across seven molecular tasks.
- Exact weighted F1 agreement across seven released GIN checkpoints.
- Documented compatibility fixes for the upstream experimental pipeline.
- Investigation of feature-to-atom attribution aggregation.
- Analysis of discrepancies between published and reproduced results.
- Completed independent attribution uniformity and robustness investigation.
- Reproducible scientific figures, execution logs and artifact manifests.

---

## 🏗️ Research Architecture

```mermaid
flowchart TD
    A["B-XAIC Molecular Dataset"] --> B["Pinned GIN Checkpoints"]
    B --> C["Molecular Graph Inference"]
    C --> D["Gradient Explainers"]
    C --> E["PGMExplainer"]
    D --> F["Atom Attribution Masks"]
    E --> F
    F --> G["Original NE and SE Evaluation"]
    G --> H["Published vs Reproduced Results"]
    F --> I["Attribution Sensitivity Analysis"]
    F --> J["Phase 4 Robustness Inv
    estigation"]
    H --> K["Scientific Figures and Reports"]
    I --> K
    J -. In progress .-> K
    K --> L["Research Repository"]
    L -. Planned .-> M["Modal Reproduction"]
    L -. Planned .-> N["Hugging Face Research App"]

    classDef input fill:#173b50,stroke:#58a6ff,color:#ffffff
    classDef method fill:#39285c,stroke:#a78bfa,color:#ffffff
    classDef results fill:#164536,stroke:#3fb950,color:#ffffff

    class A,B input
    class C,D,E,F,G,I,J method
    class H,K,L results
```

---

## 📈 Scientific Figure Gallery

All figures below were generated from experimental results or
documented published reference values.

<div align="center">

### Null and Structural Explanation Reproduction

<table>
<tr>
<td width="50%">
<img src="figures/fig1_ne_published_vs_reproduced.png" width="100%" alt="Published versus reproduced NE"/>
<p align="center"><b>Figure 1.</b> Null explanation performance</p>
</td>
<td width="50%">
<img src="figures/fig2_se_published_vs_reproduced.png" width="100%" alt="Published versus reproduced SE"/>
<p align="center"><b>Figure 2.</b> Structural explanation performance</p>
</td>
</tr>
<tr>
<td>
<img src="figures/fig3_ne_heatmap.png" width="100%" alt="NE heatmap"/>
<p align="center"><b>Figure 3.</b> Seven-task NE heatmap</p>
</td>
<td>
<img src="figures/fig4_se_heatmap.png" width="100%" alt="SE heatmap"/>
<p align="center"><b>Figure 4.</b> Seven-task SE heatmap</p>
</td>
</tr>
<tr>
<td>
<img src="figures/fig5_deviations.png" width="100%" alt="Numerical deviations"/>
<p align="center"><b>Figure 5.</b> Reproduction discrepancies</p>
</td>
<td>
<img src="figures/fig6_f1_parity.png" width="100%" alt="Checkpoint F1 parity"/>
<p align="center"><b>Figure 6.</b> Checkpoint F1 agreement</p>
</td>
</tr>
</table>

### Molecular Attribution Visualizations

<img src="figures/fig7_molecular_attributions.png" width="90%" alt="Actual molecular attribution masks"/>

**Figure 7.** Atom-level molecular explanations derived from saved attribution masks.

### Attribution Aggregation Sensitivity

<img src="figures/fig8_aggregation_sensitivity.png" width="90%" alt="Attribution aggregation sensitivity"/>

**Figure 8.** Effect of feature-to-atom attribution reduction on explanation metrics.

</div>

> All eight figures are available in PNG (300 DPI), SVG and PDF
> formats. See the [figure captions](figures/CAPTIONS.md) and
> [reproducible plotting code](scripts/generate_figures.py).

---

<!-- PHASE4-RESEARCH -->

---

## Independent Research: Attribution Uniformity Evaluation

[![Phase 4](https://img.shields.io/badge/Phase_4-Robustness_Completed-success?style=for-the-badge)](experiments/robustness/FINDINGS.md)
[![Diagnostics](https://img.shields.io/badge/Diagnostics-210K-blue?style=for-the-badge)](experiments/robustness/results/)
[![Scientific Figures](https://img.shields.io/badge/Scientific_Figures-15-6245AD?style=for-the-badge)](experiments/robustness/figures/)

Our independent investigation evaluates whether the original B-XAIC
null-explanation metric can distinguish meaningful explanations
from uninformative attribution distributions.

### Principal findings

| Attribution method or control | NE score |
|---|---:|
| All-zero attribution | 1.000 |
| Constant attribution | 1.000 |
| IID uniform noise | 0.982 |
| PGMExplainer | 0.978 |
| Deconvolution | 0.766 |
| IID Gaussian noise | 0.656 |
| Saliency | 0.591 |
| GuidedBackprop | 0.546 |
| InputXGradient | 0.543 |
| IntegratedGradients | 0.413 |
| Sparse random attribution | 0.076 |
| Single-atom attribution | 0.000 |

### Scientific observations

- Uniform random attribution achieves a descriptively higher NE
  score than PGMExplainer on the evaluated molecules.
- Within-molecule attribution shuffling changes none of the
  136,428 evaluated NE outcomes.
- Shuffling reduces structural explanation performance to chance.
- Molecular size is associated with NE performance in a
  method-dependent manner.
- PGMExplainer approaches chance-level structural performance
  for larger ground-truth molecular patterns.
- Entropy-based effective attribution support provides a
  complementary continuous uniformity diagnostic.

### Independent scientific figures

<div align="center">

<table>
<tr>
<td width="50%">
<img src="experiments/robustness/figures/p4_fig1_controls.png" width="100%" alt="Attribution control comparison"/>
<p><b>Figure 9.</b> Random and constant attribution controls</p>
</td>
<td width="50%">
<img src="experiments/robustness/figures/p4_fig2_ne_vs_size.png" width="100%" alt="NE and molecular size"/>
<p><b>Figure 10.</b> Molecular size dependence</p>
</td>
</tr>
<tr>
<td>
<img src="experiments/robustness/figures/p4_fig3_distribution_diagnostics.png" width="100%" alt="Attribution distributions"/>
<p><b>Figure 11.</b> Attribution distribution diagnostics</p>
</td>
<td>
<img src="experiments/robustness/figures/p4_fig4_composition.png" width="100%" alt="Molecular composition"/>
<p><b>Figure 12.</b> Molecular composition associations</p>
</td>
</tr>
<tr>
<td>
<img src="experiments/robustness/figures/p4_fig5_joint_ne_se.png" width="100%" alt="Joint NE and SE"/>
<p><b>Figure 13.</b> Joint NE-SE performance</p>
</td>
<td>
<img src="experiments/robustness/figures/p4_fig6_pgm_structure.png" width="100%" alt="PGMExplainer structural performance"/>
<p><b>Figure 14.</b> PGMExplainer structural performance</p>
</td>
</tr>
</table>

<img src="experiments/robustness/figures/p4_fig7_ne_vs_uniformity.png" width="85%" alt="NE versus continuous uniformity"/>

**Figure 15.** Original NE versus continuous attribution uniformity.

</div>

### Continuous attribution uniformity diagnostic

The effective fraction of atoms sharing absolute attribution mass
is evaluated using normalized exponential Shannon entropy.

For attribution probabilities p_i = |a_i| / sum(|a_j|):

$$
U = \frac{\exp(-\sum_i p_i \ln p_i)}{n}
$$

This diagnostic measures attribution concentration rather than
model faithfulness. It is undefined for all-zero attribution masks.

### Scientific interpretation

The specified hackathon falsification criterion was not triggered.
The original NE comparison remains supported under the tested
configuration.

However, the high NE scores achieved by random and constant
controls demonstrate that the metric alone is insufficient
evidence of model-specific explanation faithfulness.

Similar NE scores do not establish statistical equivalence
between PGMExplainer and random noise.

The independent analysis is exploratory where indicated, uses
one split and one checkpoint per task, and does not establish
causal mechanisms.

### Research artifacts

- [Full independent research report](experiments/robustness/FINDINGS.md)
- [Phase 4 reproduction instructions](experiments/robustness/README.md)
- [Machine-readable results](experiments/robustness/results/)
- [Scientific figure captions](experiments/robustness/figures/CAPTIONS.md)
- [Analysis scripts](experiments/robustness/scripts/)
- [Execution logs](experiments/robustness/logs/)
- [Integrity manifests](experiments/robustness/manifests/)

<!-- PHASE4-RESEARCH-END -->

---

## 📖 Scientific Reproduction Report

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

---

## 🗺️ Research Roadmap

| Milestone | Status |
|---|---|
| Paper and repository feasibility investigation | ✅ Completed |
| CPU smoke test | ✅ Completed |
| Gradient explainer reproduction | ✅ Completed |
| PGMExplainer reproduction | ✅ Completed |
| Attribution sensitivity analysis | ✅ Completed |
| Scientific figure production | ✅ Completed |
| Research artifact preservation | ✅ Completed |
| GitHub repository integration | ✅ Completed |
| Independent robustness investigation | ✅ Completed |
| Independent Modal reproduction | ⏳ Planned |
| Interactive research application | ⏳ Planned |
| Final competition submission | ⏳ Planned |

---

## 🔐 Research Integrity

- Original experimental artifacts are preserved.
- Upstream code and data revisions are pinned.
- Compatibility changes are documented.
- Alternative evaluation methods are distinguished from primary results.
- Scientific limitations and negative findings are reported.
- AI assistance is transparently disclosed.
- Final scientific conclusions remain subject to human review.

See [AI Usage](AI_USAGE.md),
[Third-Party Attribution](THIRD_PARTY.md),
and [Artifact Manifests](manifests/).

---

## 👨‍🔬 Author

<div align="center">

### Elijah Adetomiwa Adeniji

**Biochemistry · Computational Biology · Artificial Intelligence**

Research interests: Molecular Bioinformatics, Explainable AI,
Computational Biochemistry and Trustworthy Machine Learning.

[![GitHub](https://img.shields.io/badge/GitHub-DataGuy--Eterniti-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/DataGuy-Eterniti)

</div>

---

<div align="center">

**Built at the intersection of chemistry, biology and artificial intelligence.**

NeurIPS 2026 × ML Intern Reproduction Hackathon

Research code: MIT License. Third-party materials retain their
respective licenses.

</div>


<!-- PHASE5_RESEARCH_START -->

## Independent cross-environment validation

| Research metric | Result |
|---|---:|
| Molecular test positions | 5,000 |
| Prediction tasks | 7 |
| Explanation methods | 6 |
| Principal explanation evaluations | 420,000 |
| Targeted repeat evaluations | 10,000 |
| Verified persistent artifacts | 84/84 |
| Per-molecule reporting agreement | 98.23% |
| Scientific figures | 35 |
| Figure exports | 105 |

![Cross-environment agreement](modal_app/results/phase5e/figures/p5_fig16_parity.png)

![Uniformity comparison](modal_app/results/phase5f/comparative_figures/p5_fig31_uniformity_density.png)

![Numerical discrepancy profile](modal_app/results/phase5f/comparative_figures/p5_fig34_graph_discrepancies.png)

- [Complete scientific figure gallery](FIGURE_GALLERY.md)
- [Cross-environment scientific report](reports/CROSS_ENVIRONMENT_VALIDATION.md)
- [Aggregate validation results](modal_app/results/phase5e/)
- [Independent robustness replication](modal_app/results/phase5f/)

Research status: experimental investigation completed;
manuscript and interactive application development pending.
Not peer reviewed.

<!-- PHASE5_RESEARCH_END -->
