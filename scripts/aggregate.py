"""Aggregate B-XAIC node-explanation results (5 gradient explainers + PGMExplainer, 7 tasks).

Per-task NE/SE are the means of the per-graph scores written by the authors' evaluate_explanations.py
(<task>_<explainer>_res.pt). Nothing is re-scored here.

Usage (from the repository root, with the environment active):
    python scripts/aggregate.py
Writes results/results.csv, results/summary.csv, results/per_graph_scores.csv.gz
"""
import csv, gzip, json, os, re
import numpy as np, torch
from sklearn.metrics import f1_score
from common import *

T15 = json.load(open(os.path.join(RESULTS, "table15_ref.json")))  # only PAINS and rings-max are tabulated in the paper


def timed(path):
    if not os.path.exists(path):
        return None, None
    m = re.search(r"\[timed\] exit=(\d+) wall_s=([\d.]+) user_s=([\d.]+) sys_s=([\d.]+) peak_rss_MB=(\d+)", open(path, errors="ignore").read())
    return (float(m[2]), int(m[5])) if m else (None, None)


rows, per_graph = [], []
for x in EXPL:
    for t in TASKS:
        tag = f"{t}_{x}"
        r = dict(task=t, explainer=x)
        if not os.path.exists(os.path.join(OUT, f"{tag}_res.pt")):
            r["status"] = "missing"
            rows.append(r)
            continue
        res = torch.load(os.path.join(OUT, f"{tag}_res.pt"), weights_only=False)
        m = res["metrics"]
        ne, se = m["empty_ex"].double(), m["non_empty_ex"].double()
        ex = torch.load(os.path.join(OUT, f"{tag}.pt"), weights_only=False)["explanations"]
        y = torch.stack([e.y.flatten()[0] for e in ex])
        p = torch.stack([e.pred.flatten().argmax() for e in ex])
        a = res["explainer_args"]
        we, rsse = timed(os.path.join(LOGS, f"extract_{tag}.log"))
        wv, rssv = timed(os.path.join(LOGS, f"evaluate_{tag}.log"))
        r.update(status="ok", n_graphs=len(ex), n_NE=len(ne), NE=ne.mean().item(), n_SE=len(se), SE=se.mean().item(),
                 f1_stored=float(m["f1"]), f1_recomputed=f1_score(y, p, average="weighted"),
                 nan_masks=sum(bool(torch.isnan(e.node_mask).any()) for e in ex),
                 extract_wall_s=we, extract_peak_rss_MB=rsse, evaluate_wall_s=wv, evaluate_peak_rss_MB=rssv,
                 seed=a["seed"], trials=a["trials"], batch_size=a["batch_size"], explanation_type=a["explanation_type"],
                 node_mask_type=a["node_mask_type"], edge_mask_type=a["edge_mask_type"], perturb=a.get("perturb"),
                 split=res["model_args"]["split"], model_seed=res["model_args"]["seed"])
        for k in ("NE", "SE"):
            ref = T15.get(f"{t}|{k}|all", {}).get(T15_COL[x])
            r[f"paper_T15_{k}"] = ref
            r[f"dev_T15_{k}"] = (r[k] - float(ref)) if ref else None
        rows.append(r)
        # per-graph scores, in test-set order (same order as the authors' evaluation loop)
        i_ne = i_se = 0
        for pos, e in enumerate(ex):
            gt = e.gt_node_mask
            if gt.min() == gt.max():
                kind, s = "NE", float(ne[i_ne]); i_ne += 1
            else:
                kind, s = "SE", float(se[i_se]); i_se += 1
            per_graph.append((t, x, pos, int(y[pos]), int(p[pos]), int(gt.shape[0]), int(gt.sum()), kind, f"{s:.6f}"))
        assert i_ne == len(ne) and i_se == len(se)

keys = []
for r in rows:
    keys += [k for k in r if k not in keys]
with open(os.path.join(RESULTS, "results.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
with gzip.open(os.path.join(RESULTS, "per_graph_scores.csv.gz"), "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["task", "explainer", "test_position", "y", "pred", "n_nodes", "n_gt_nodes", "kind", "score"])
    w.writerows(per_graph)

summ = []
for x in EXPL:
    rr = [r for r in rows if r["explainer"] == x and r.get("status") == "ok"]
    if not rr:
        continue
    ne = np.array([r["NE"] for r in rr]); se = np.array([r["SE"] for r in rr])
    sd = lambda v, d: float(v.std(ddof=d)) if len(v) > d else None
    s = dict(explainer=x, n_tasks=len(rr), NE_mean=ne.mean(), NE_sd_pop=sd(ne, 0), NE_sd_sample=sd(ne, 1),
             SE_mean=se.mean(), SE_sd_pop=sd(se, 0), SE_sd_sample=sd(se, 1), avg=(ne.mean() + se.mean()) / 2,
             paper_T4_NE=T4[x][0], paper_T4_NE_sd=T4[x][1], paper_T4_SE=T4[x][2], paper_T4_SE_sd=T4[x][3],
             paper_T10_NE=T10[x][0], paper_T10_NE_sd=T10[x][1])
    s.update(dev_NE_T10=s["NE_mean"] - T10[x][0], dev_SE_T4=s["SE_mean"] - T4[x][2])
    summ.append(s)
with open(os.path.join(RESULTS, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(summ[0])); w.writeheader(); w.writerows(summ)

# Official hackathon falsification criterion (results/hackathon_claim_2505.22252.json)
S = {s["explainer"]: s for s in summ}
if "PGMExplainer" in S and S["PGMExplainer"]["n_tasks"] == 7:
    pgm = S["PGMExplainer"]["NE_mean"]
    crit = dict(PGMExplainer_NE=pgm, PGM_below_0p8=bool(pgm < 0.8),
                gaps={x: pgm - S[x]["NE_mean"] for x in ("Saliency", "IntegratedGradients", "GuidedBackprop")})
    crit["any_gradient_within_0p2_of_PGM"] = bool(any(g < 0.2 for g in crit["gaps"].values()))
    crit["falsification_condition_met"] = bool(crit["PGM_below_0p8"] or crit["any_gradient_within_0p2_of_PGM"])
    json.dump(crit, open(os.path.join(RESULTS, "falsification_check.json"), "w"), indent=1)
    print(json.dumps(crit, indent=1))
for s in summ:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
