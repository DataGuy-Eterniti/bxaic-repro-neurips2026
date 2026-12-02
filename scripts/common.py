"""Shared paths and published reference values (arXiv 2505.22252v2)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.environ.get("BXAIC_UPSTREAM", os.path.join(ROOT, "external", "B-XAIC"))
OUT = os.path.join(UPSTREAM, "out")      # per-graph attribution masks (*.pt), not tracked in git
LOGS = os.path.join(ROOT, "logs")
RESULTS = os.path.join(ROOT, "results")
TASKS = ["B", "P", "X", "indole", "PAINS", "rings-count", "rings-max"]
GRAD = ["Saliency", "Deconvolution", "InputXGradient", "GuidedBackprop", "IntegratedGradients"]
EXPL = GRAD + ["PGMExplainer"]
# Table 4 (node columns): NE mean, NE sd, SE mean, SE sd
T4 = {"Saliency": (0.51, 0.12, 0.85, 0.12), "Deconvolution": (0.79, 0.10, 0.81, 0.09), "InputXGradient": (0.54, 0.14, 0.83, 0.14),
      "GuidedBackprop": (0.41, 0.12, 0.87, 0.09), "IntegratedGradients": (0.39, 0.26, 0.85, 0.13), "PGMExplainer": (0.98, 0.02, 0.76, 0.18)}
# Table 10, 1.5x IQR column: node NE mean, sd
T10 = {"Saliency": (0.513, 0.124), "Deconvolution": (0.788, 0.100), "InputXGradient": (0.536, 0.137),
       "GuidedBackprop": (0.408, 0.121), "IntegratedGradients": (0.386, 0.260), "PGMExplainer": (0.979, 0.020)}
T15_COL = {"Saliency": "Saliency", "Deconvolution": "Deconvolution", "InputXGradient": "InputXGradient",
           "GuidedBackprop": "GuidedBackprop", "IntegratedGradients": "IntegratedGradients", "PGMExplainer": "PGMExp"}
def use_upstream():
    """Make the authors' modules importable (bxaic, evaluate_explanations, ...)."""
    if UPSTREAM not in sys.path: sys.path.insert(0, UPSTREAM)
