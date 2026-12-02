#!/bin/bash
# usage: scripts/run_one.sh TASK EXPLAINER   (gradient explainers; README configuration of the upstream repo)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; UP="${BXAIC_UPSTREAM:-$ROOT/external/B-XAIC}"
. "$ROOT/venv/bin/activate"; cd "$UP"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
T=$1; X=$2; tag=${T}_${X}
[ -f out/${tag}_res.pt ] && { echo "skip $tag"; exit 0; }
(date -u; python "$ROOT/scripts/timed.py" python extract_explanations.py --model_path models_weights/${T}_0_GIN.pt --save_path out/${tag}.pt --explainer_type $X --explanation_type phenomenon --node_mask_type attributes --edge_mask_type none) > "$ROOT/logs/extract_${tag}.log" 2>&1
(date -u; python "$ROOT/scripts/timed.py" python evaluate_explanations.py --explanations_path out/${tag}.pt --mask_to_eval node --save_path out/${tag}_res.pt) > "$ROOT/logs/evaluate_${tag}.log" 2>&1
echo "done $tag"
