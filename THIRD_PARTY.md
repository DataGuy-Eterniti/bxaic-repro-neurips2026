# Third-party material and attribution

This repository does not redistribute upstream code, model weights or data. `scripts/fetch_artifacts.sh`
downloads them from their original locations at pinned revisions.

| Material | Source | Pin | License | How it is used here |
|---|---|---|---|---|
| B-XAIC code and GIN checkpoints | https://github.com/mproszewska/B-XAIC | commit `69efcd74d9e0cfcf0a2f95a72fc8f04ce4275f52` | MIT, Copyright (c) 2025 Magdalena Proszewska | Fetched; run unmodified except for `patches/bxaic-69efcd7-compat.patch` |
| B-XAIC dataset | https://huggingface.co/datasets/mproszewska/B-XAIC | revision `2d7381c9d18099af2eeeaa040cf80fde494d228c` | CC-BY-SA-4.0 | Fetched; not redistributed |
| ProtGNN | https://github.com/zaixizhang/ProtGNN | commit `5445ffd01a9ac27aff6cc092a15da97cf18027cd` | see upstream repository | Fetched because upstream imports it; not used for GIN |
| PyTorch Geometric `PGMExplainer` | https://github.com/pyg-team/pytorch_geometric | release 2.5.3 | MIT | Used as installed; `scripts/pgm_shim.py` clamps one index at run time |
| Paper | arXiv:2505.22252v2 (NeurIPS 2026 Evaluations & Datasets Track) | v2, 5 Nov 2026 | CC-BY-SA-4.0 | Published numbers are quoted in `scripts/common.py` and `results/table15_ref.json` |
| Hackathon claim record | https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers (`site/p/2505.22252.json`) | fetched 1 Dec 2026 | see dataset card | Copied to `results/hackathon_claim_2505.22252.json` for reference |

`patches/bxaic-69efcd7-compat.patch` is a derivative of the MIT-licensed upstream file `extract_explanations.py`;
the upstream copyright notice above applies to the patched lines.

`results/fig7_molecules.json` and `figures/fig7_*` show two molecules from the B-XAIC dataset (CC-BY-SA-4.0,
Proszewska et al.); these derived items are shared under the same license.

Please cite the original paper when using any of this:

> M. Proszewska, T. Danel, A. Antoszek, D. Rymarczyk. "B-XAIC Dataset: Benchmarking Explainable AI for Graph
> Neural Networks Using Chemical Data." NeurIPS 2026 Evaluations & Datasets Track. arXiv:2505.22252.
