"""Aggregate B-XAIC gradient-explainer node results. Run from ~/bxaic/B-XAIC with the venv:
   python ../aggregate.py   -> ../results.csv, ../summary.csv
Per-task NE/SE are the means of the per-graph scores saved by the authors' evaluate_explanations.py."""
import csv, json, re, os, numpy as np, torch
from sklearn.metrics import f1_score
TASKS = ["B", "P", "X", "indole", "PAINS", "rings-count", "rings-max"]
EXPL = ["Saliency", "Deconvolution", "InputXGradient", "GuidedBackprop", "IntegratedGradients"]
T4 = {"Saliency": (0.51, 0.12, 0.85, 0.12), "Deconvolution": (0.79, 0.10, 0.81, 0.09), "InputXGradient": (0.54, 0.14, 0.83, 0.14),
      "GuidedBackprop": (0.41, 0.12, 0.87, 0.09), "IntegratedGradients": (0.39, 0.26, 0.85, 0.13)}  # NE, sd, SE, sd (Table 4, nodes)
T10 = {"Saliency": (0.513, 0.124), "Deconvolution": (0.788, 0.100), "InputXGradient": (0.536, 0.137),
       "GuidedBackprop": (0.408, 0.121), "IntegratedGradients": (0.386, 0.260)}  # NE at 1.5xIQR (Table 10)
T15 = json.load(open("../table15_ref.json"))  # only PAINS and rings-max are tabulated in the paper

def timed(path):
    m = re.search(r"\[timed\] exit=(\d+) wall_s=([\d.]+) user_s=([\d.]+) sys_s=([\d.]+) peak_rss_MB=(\d+)", open(path, errors="ignore").read())
    return (int(m[1]), float(m[2]), int(m[5])) if m else (None, None, None)

rows = []
for x in EXPL:
    for t in TASKS:
        tag = f"{t}_{x}"; r = dict(task=t, explainer=x)
        if not os.path.exists(f"out/{tag}_res.pt"):
            r["status"] = "missing"; rows.append(r); continue
        res = torch.load(f"out/{tag}_res.pt", weights_only=False); m = res["metrics"]
        ne, se = m["empty_ex"].double(), m["non_empty_ex"].double()
        ex = torch.load(f"out/{tag}.pt", weights_only=False)["explanations"]
        y = torch.stack([e.y for e in ex]).flatten(); p = torch.stack([e.pred for e in ex]).argmax(-1)
        a = res["explainer_args"]
        _, we, rsse = timed(f"logs/extract_{tag}.log"); _, wv, rssv = timed(f"logs/evaluate_{tag}.log")
        r.update(status="ok", n_graphs=len(ex), n_NE=len(ne), NE=ne.mean().item(), n_SE=len(se), SE=se.mean().item(),
                 f1_stored=float(m["f1"]), f1_recomputed=f1_score(y, p, average="weighted"),
                 nan_masks=sum(bool(torch.isnan(e.node_mask).any()) for e in ex),
                 extract_wall_s=we, extract_peak_rss_MB=rsse, evaluate_wall_s=wv, evaluate_peak_rss_MB=rssv,
                 seed=a["seed"], trials=a["trials"], batch_size=a["batch_size"], explanation_type=a["explanation_type"],
                 node_mask_type=a["node_mask_type"], edge_mask_type=a["edge_mask_type"], split=res["model_args"]["split"], model_seed=res["model_args"]["seed"])
        for k in ("NE", "SE"):
            ref = T15.get(f"{t}|{k}|all", {}).get(x)
            r[f"paper_T15_{k}"] = ref; r[f"dev_T15_{k}"] = (r[k] - float(ref)) if ref else None
        rows.append(r)
keys = []
for r in rows:
    keys += [k for k in r if k not in keys]
with open("../results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
summ = []
for x in EXPL:
    rr = [r for r in rows if r["explainer"] == x and r.get("status") == "ok"]
    ne = np.array([r["NE"] for r in rr]); se = np.array([r["SE"] for r in rr])
    s = dict(explainer=x, n_tasks=len(rr), NE_mean=ne.mean(), NE_sd_pop=ne.std(), NE_sd_sample=ne.std(ddof=1) if len(rr) > 1 else None,
             SE_mean=se.mean(), SE_sd_pop=se.std(), SE_sd_sample=se.std(ddof=1) if len(rr) > 1 else None, avg=(ne.mean() + se.mean()) / 2,
             paper_T4_NE=T4[x][0], paper_T4_NE_sd=T4[x][1], paper_T4_SE=T4[x][2], paper_T4_SE_sd=T4[x][3], paper_T10_NE=T10[x][0], paper_T10_NE_sd=T10[x][1])
    s.update(dev_NE_T10=s["NE_mean"] - T10[x][0], dev_SE_T4=s["SE_mean"] - T4[x][2]); summ.append(s)
with open("../summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(summ[0])); w.writeheader(); w.writerows(summ)
for s in summ: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
