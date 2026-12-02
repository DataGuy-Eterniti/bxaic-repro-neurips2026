#!/bin/bash
# usage: scripts/run_pgm_one.sh TASK   (authors' PGMExplainer branch: 100 perturbation samples, perturb=zero,
#        max_subgraph_size = n_nodes; scripts/pgm_shim.py clamps the out-of-bounds argpartition index)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; UP="${BXAIC_UPSTREAM:-$ROOT/external/B-XAIC}"
. "$ROOT/venv/bin/activate"; cd "$UP"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$UP:$ROOT/scripts"
T=$1; tag=${T}_PGMExplainer
[ -f out/${tag}_res.pt ] && { echo "skip $tag"; exit 0; }
(date -u; python "$ROOT/scripts/timed.py" python "$ROOT/scripts/run_pgm.py" --model_path models_weights/${T}_0_GIN.pt --save_path out/${tag}.pt --explainer_type PGMExplainer --explanation_type phenomenon --node_mask_type object --edge_mask_type none) > "$ROOT/logs/extract_${tag}.log" 2>&1
(date -u; python "$ROOT/scripts/timed.py" python evaluate_explanations.py --explanations_path out/${tag}.pt --mask_to_eval node --save_path out/${tag}_res.pt) > "$ROOT/logs/evaluate_${tag}.log" 2>&1
echo "done $tag"
