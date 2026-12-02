#!/bin/bash
# Full pipeline: 35 gradient cells + 7 PGMExplainer cells, then aggregation, sensitivity analysis and figures.
# Roughly 1 h (gradient) + 2 h (PGMExplainer) wall-clock on 4 CPU cores; ~1 GB RAM per process.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; P=${PARALLEL:-3}
TASKS="B P X indole PAINS rings-count rings-max"
for X in Saliency InputXGradient Deconvolution GuidedBackprop IntegratedGradients; do for T in $TASKS; do echo "$T $X"; done; done | xargs -P "$P" -L 1 scripts/run_one.sh
for T in $TASKS; do echo "$T"; done | xargs -P "$P" -L 1 scripts/run_pgm_one.sh
. venv/bin/activate
python scripts/aggregate.py && python scripts/sensitivity.py && python scripts/generate_figures.py
