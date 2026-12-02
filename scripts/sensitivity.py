"""Sensitivity analysis (NOT the primary reproduction): how the reduction of the [n_nodes, 11] feature
attribution matrix to one score per atom changes NE and SE. Reuses saved masks; no explainer is re-run.
  signed_sum : mask.sum(-1)        -> the authors' evaluate_explanations.py (primary result)
  abs_of_sum : mask.sum(-1).abs()
  sum_of_abs : mask.abs().sum(-1)
NE and SE use the authors' no_outliers() and sklearn roc_auc_score, exactly as in evaluate_explanations.py.
Usage: python scripts/sensitivity.py -> results/sensitivity_aggregation.csv, results/sensitivity_summary.csv"""
import csv, os, numpy as np, torch
from sklearn.metrics import roc_auc_score
from common import *
use_upstream()
from evaluate_explanations import no_outliers
AGG = {"signed_sum": lambda m: m.sum(-1), "abs_of_sum": lambda m: m.sum(-1).abs(), "sum_of_abs": lambda m: m.abs().sum(-1)}
rows = []
for x in GRAD:
    for t in TASKS:
        ex = torch.load(os.path.join(OUT, f"{t}_{x}.pt"), weights_only=False)["explanations"]
        sc = {a: {"NE": [], "SE": []} for a in AGG}
        for e in ex:
            m = torch.nan_to_num(e.node_mask.detach()); gt = e.gt_node_mask
            for a, f in AGG.items():
                v = f(m)
                if gt.min() == gt.max(): sc[a]["NE"].append(no_outliers(v))
                else: sc[a]["SE"].append(roc_auc_score(gt, v))
        for a in AGG:
            rows.append(dict(task=t, explainer=x, aggregation=a, n_NE=len(sc[a]["NE"]), NE=float(np.mean(sc[a]["NE"])),
                             n_SE=len(sc[a]["SE"]), SE=float(np.mean(sc[a]["SE"]))))
        print(t, x, {a: (round(np.mean(sc[a]["NE"]), 3), round(np.mean(sc[a]["SE"]), 3)) for a in AGG}, flush=True)
with open(os.path.join(RESULTS, "sensitivity_aggregation.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
summ = []
for x in GRAD:
    for a in AGG:
        r = [q for q in rows if q["explainer"] == x and q["aggregation"] == a]
        ne = np.array([q["NE"] for q in r]); se = np.array([q["SE"] for q in r])
        summ.append(dict(explainer=x, aggregation=a, NE_mean=ne.mean(), NE_sd_pop=ne.std(), SE_mean=se.mean(), SE_sd_pop=se.std(),
                         paper_NE=T10[x][0], paper_SE=T4[x][2], dev_NE=ne.mean() - T10[x][0], dev_SE=se.mean() - T4[x][2]))
with open(os.path.join(RESULTS, "sensitivity_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(summ[0])); w.writeheader(); w.writerows(summ)
for s in summ: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
