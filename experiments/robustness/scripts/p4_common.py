"""Phase 4 (independent extension) shared definitions. Reads Phase 3 artifacts read-only."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.environ.get("BXAIC_UPSTREAM", os.path.expanduser("~/bxaic/B-XAIC"))      # masks in out/, data in data/
PHASE3 = os.environ.get("BXAIC_PHASE3", os.path.expanduser("~/bxaic-repro-neurips2026"))  # results/per_graph_scores.csv.gz
RES, FIG, CACHE = (os.path.join(ROOT, d) for d in ("results", "figures", "cache"))
TASKS = ["B", "P", "X", "indole", "PAINS", "rings-count", "rings-max"]
GRAD = ["Saliency", "Deconvolution", "InputXGradient", "GuidedBackprop", "IntegratedGradients"]
EXPL = GRAD + ["PGMExplainer"]
SEEDS = list(range(10))
SHORT = {"Saliency": "Saliency", "Deconvolution": "Deconv.", "InputXGradient": "Input×Grad", "GuidedBackprop": "GuidedBP",
         "IntegratedGradients": "IntegGrad", "PGMExplainer": "PGMExpl."}
