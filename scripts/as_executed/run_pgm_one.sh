#!/bin/bash
# usage: run_pgm_one.sh TASK   (authors' PGMExplainer branch, 100 perturbation samples, clamp shim)
cd ~/bxaic/B-XAIC && . ../venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:..
T=$1; tag=${T}_PGMExplainer
[ -f out/${tag}_res.pt ] && { echo "skip $tag"; exit 0; }
(date -u; python ../timed.py python ../run_pgm.py --model_path models_weights/${T}_0_GIN.pt --save_path out/${tag}.pt --explainer_type PGMExplainer --explanation_type phenomenon --node_mask_type object --edge_mask_type none) > logs/extract_${tag}.log 2>&1
(date -u; python ../timed.py python evaluate_explanations.py --explanations_path out/${tag}.pt --mask_to_eval node --save_path out/${tag}_res.pt) > logs/evaluate_${tag}.log 2>&1
echo "done $tag $(grep -h '\[timed\]' logs/extract_${tag}.log logs/evaluate_${tag}.log | tr '\n' ' ')"
