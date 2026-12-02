"""Step 2: all Phase 4 analyses. Reuses saved masks (cache/atoms.npz) and Phase 3 per-graph scores; runs no explainer.

NE here is computed with the same operations as the authors' evaluate_explanations.no_outliers (torch.quantile on the
atom scores in their native dtype, Tukey 1.5xIQR fences, strict inequalities) and is validated graph-by-graph against the Phase 3
scores written by the authors' script. SE uses a rank-based AUROC that is validated against the stored
sklearn.roc_auc_score values.

Outputs (results/): validation.json, controls_by_task.csv, controls_summary.csv, per_graph_diagnostics.csv.gz,
cell_diagnostics.csv, size_bins.csv, size_logit.csv, composition_logit.csv, composition_strata.csv,
pgm_structure.csv, pgm_by_pattern_size.csv, uniformity_cells.csv, bootstrap_task_means.csv, summary.json
"""
import csv, gzip, json, os, time, warnings
import numpy as np, torch
from scipy.stats import rankdata, spearmanr
import statsmodels.api as sm
from p4_common import *

warnings.filterwarnings("ignore")
T0 = time.time()
A = np.load(os.path.join(CACHE, "atoms.npz"))
sizes = A["sizes"]; N = len(sizes); off = np.concatenate([[0], np.cumsum(sizes)])
D = list(csv.DictReader(open(os.path.join(RES, "molecule_descriptors.csv"))))
desc = {k: np.array([float(r[k]) for r in D]) for k in ("n_atoms", "n_hetero", "hetero_frac", "n_rings", "aromatic_frac", "n_elements", "bertz_ct")}
assert (desc["n_atoms"] == sizes).all()
GT = {t: A[f"gt|{t}"] for t in TASKS}
gtl = {t: [GT[t][off[i]:off[i + 1]] for i in range(N)] for t in TASKS}
# NE eligibility exactly as in the authors' evaluator: ground truth constant over the molecule (gt.min() == gt.max())
is_ne = {t: np.array([g.min() == g.max() for g in gtl[t]]) for t in TASKS}
n_gt = {t: np.array([g.sum() for g in gtl[t]]) for t in TASKS}
SUMMARY = {}


def tukey(v):
    """Returns (q1, q3, n_outliers) with the authors' operations (torch.quantile, 1.5 IQR, strict inequalities)."""
    x = torch.from_numpy(v)
    q1 = torch.quantile(x, 0.25); q3 = torch.quantile(x, 0.75); iqr = q3 - q1
    return float(q1), float(q3), int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())


def ne_pass(v):
    return float(tukey(v)[2] == 0)


def auroc(gt, v):
    """Mann-Whitney AUROC with average ranks for ties (equals sklearn.roc_auc_score)."""
    r = rankdata(v); npos = gt.sum(); nneg = len(gt) - npos
    return (r[gt].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def uniformity(v):
    """Effective-fraction uniformity U = exp(H(p)) / n with p = |v| / sum|v|. NaN (undefined) for an all-zero mask."""
    a = np.abs(v.astype(np.float64)); s = a.sum()
    if s == 0: return np.nan
    p = a[a > 0] / s
    return float(np.exp(-(p * np.log(p)).sum()) / len(v))


def wilson(k, n, z=1.959964):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def bh(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); q = np.full(len(p), np.nan); m = ok.sum()
    if m == 0: return q
    o = np.argsort(p[ok]); r = p[ok][o] * m / (np.arange(m) + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    qq = np.empty(m); qq[o] = np.minimum(r, 1); q[ok] = qq
    return q


def wcsv(name, rows):
    keys = []
    for r in rows: keys += [k for k in r if k not in keys]
    with open(os.path.join(RES, name), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    print(f"[{time.time() - T0:5.0f}s] wrote {name} ({len(rows)} rows)", flush=True)


# ---------------------------------------------------------------- per-graph diagnostics + validation
stored = {}
with gzip.open(os.path.join(PHASE3, "results", "per_graph_scores.csv.gz"), "rt") as f:
    for r in csv.DictReader(f):
        stored[r["task"], r["explainer"], int(r["test_position"])] = (r["kind"], float(r["score"]))
PG = {}          # (task, explainer) -> dict of arrays over the 5,000 molecules
val = dict(ne_checked=0, ne_mismatch=0, se_checked=0, se_max_abs_diff=0.0, kind_mismatch=0)
for t in TASKS:
    for e in EXPL:
        sc = A[f"score|{t}|{e}"]; sa = A[f"sumabs|{t}|{e}"] if e in GRAD else None
        d = {k: np.full(N, np.nan) for k in ("score", "iqr", "const", "zero_frac", "n_out", "U", "cancel", "distinct_frac", "top_tie_frac")}
        for i in range(N):
            v = sc[off[i]:off[i + 1]]; q1, q3, nout = tukey(v)
            d["iqr"][i] = q3 - q1; d["const"][i] = float(v.max() == v.min()); d["zero_frac"][i] = float((v == 0).mean())
            d["n_out"][i] = nout; d["U"][i] = uniformity(v)
            d["distinct_frac"][i] = len(np.unique(v)) / len(v); d["top_tie_frac"][i] = float((v == v.max()).mean())
            if sa is not None:
                den = float(sa[off[i]:off[i + 1]].astype(np.float64).sum())
                d["cancel"][i] = 1 - float(np.abs(v.astype(np.float64)).sum()) / den if den > 0 else np.nan
            kind, s = stored[t, e, i]
            if is_ne[t][i]:
                d["score"][i] = float(nout == 0); val["ne_checked"] += 1
                val["ne_mismatch"] += int(d["score"][i] != s); val["kind_mismatch"] += int(kind != "NE")
            else:
                d["score"][i] = auroc(gtl[t][i], v); val["se_checked"] += 1
                val["se_max_abs_diff"] = max(val["se_max_abs_diff"], abs(d["score"][i] - s)); val["kind_mismatch"] += int(kind != "SE")
        PG[t, e] = d
    print(f"[{time.time() - T0:5.0f}s] diagnostics {t}", flush=True)
json.dump(val, open(os.path.join(RES, "validation.json"), "w"), indent=1); SUMMARY["validation"] = val
print(val, flush=True)
with gzip.open(os.path.join(RES, "per_graph_diagnostics.csv.gz"), "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["task", "explainer", "test_position", "kind", "score", "n_atoms", "n_gt_atoms", "iqr", "constant_mask", "zero_frac",
                "n_outliers", "uniformity_U", "cancellation", "distinct_frac", "top_tie_frac"])
    for (t, e), d in PG.items():
        for i in range(N):
            w.writerow([t, e, i, "NE" if is_ne[t][i] else "SE", f"{d['score'][i]:.6f}", sizes[i], n_gt[t][i], f"{d['iqr'][i]:.6g}", int(d["const"][i]),
                        f"{d['zero_frac'][i]:.4f}", int(d["n_out"][i]), f"{d['U'][i]:.5f}", f"{d['cancel'][i]:.5f}", f"{d['distinct_frac'][i]:.4f}", f"{d['top_tie_frac'][i]:.4f}"])

# ---------------------------------------------------------------- 1. controls
def gen(control, seed, n):
    rs = np.random.RandomState(1000 * seed + 17)
    out = []
    for k in n:
        if control == "zero": v = np.zeros(k)
        elif control == "constant": v = np.ones(k)
        elif control == "gaussian": v = rs.standard_normal(k)
        elif control == "uniform": v = rs.uniform(0, 1, k)
        elif control == "sparse_bernoulli_0.1": v = (rs.uniform(size=k) < 0.1) * rs.uniform(0, 1, k)
        elif control == "single_atom": v = np.zeros(k); v[rs.randint(k)] = 1.0
        out.append(v.astype(np.float32))
    return out

CONTROLS = ["zero", "constant", "gaussian", "uniform", "sparse_bernoulli_0.1", "single_atom"]
crow = []; CTRL_NE = {}   # control -> array [seed, molecule] of NE pass (task independent); U likewise
CTRL_U = {}
for c in CONTROLS:
    seeds = [0] if c in ("zero", "constant") else SEEDS
    nep = np.zeros((len(seeds), N)); uu = np.zeros((len(seeds), N)); se = {t: np.full((len(seeds), N), np.nan) for t in TASKS}
    for si, s in enumerate(seeds):
        vs = gen(c, s, sizes)
        for i, v in enumerate(vs):
            nep[si, i] = ne_pass(v); uu[si, i] = uniformity(v)
            for t in TASKS:
                if not is_ne[t][i]: se[t][si, i] = auroc(gtl[t][i], v)
    CTRL_NE[c] = nep; CTRL_U[c] = uu
    for t in TASKS:
        ne_s = nep[:, is_ne[t]].mean(1); se_s = np.nanmean(se[t], 1)
        crow.append(dict(control=c, task=t, n_seeds=len(seeds), n_NE=int(is_ne[t].sum()), NE_mean=ne_s.mean(), NE_sd_seeds=ne_s.std(ddof=1) if len(seeds) > 1 else 0.0,
                         n_SE=int((~is_ne[t]).sum()), SE_mean=se_s.mean(), SE_sd_seeds=se_s.std(ddof=1) if len(seeds) > 1 else 0.0,
                         U_mean_NE_graphs=float(np.nanmean(uu[:, is_ne[t]])), U_undefined_frac=float(np.isnan(uu).mean())))
    print(f"[{time.time() - T0:5.0f}s] control {c}", flush=True)
# within-molecule shuffles of the existing masks (NE is permutation invariant; verified on seed 0)
shuf_inv = dict(checked=0, changed=0)
for e in EXPL:
    for t in TASKS:
        sc = A[f"score|{t}|{e}"]; se_seed = []; ne_seed = []
        for s in SEEDS:
            rs = np.random.RandomState(1000 * s + 29); acc = []; nacc = []
            for i in range(N):
                v = sc[off[i]:off[i + 1]][rs.permutation(sizes[i])]
                if is_ne[t][i]:
                    if s == 0:
                        p = ne_pass(v); nacc.append(p); shuf_inv["checked"] += 1; shuf_inv["changed"] += int(p != PG[t, e]["score"][i])
                else:
                    acc.append(auroc(gtl[t][i], v))
            se_seed.append(np.mean(acc))
            if s == 0: ne_seed = np.mean(nacc)
        orig_ne = PG[t, e]["score"][is_ne[t]].mean(); orig_se = PG[t, e]["score"][~is_ne[t]].mean()
        crow.append(dict(control=f"shuffled_{e}", task=t, n_seeds=10, n_NE=int(is_ne[t].sum()), NE_mean=ne_seed, NE_sd_seeds=0.0,
                         n_SE=int((~is_ne[t]).sum()), SE_mean=np.mean(se_seed), SE_sd_seeds=np.std(se_seed, ddof=1), original_NE=orig_ne, original_SE=orig_se))
    print(f"[{time.time() - T0:5.0f}s] shuffle {e}", flush=True)
SUMMARY["shuffle_NE_invariance"] = shuf_inv
wcsv("controls_by_task.csv", crow)
cs = []
for c in sorted({r["control"] for r in crow}, key=lambda x: [r["control"] for r in crow].index(x)):
    rr = [r for r in crow if r["control"] == c]
    cs.append(dict(control=c, NE_mean_7tasks=np.mean([r["NE_mean"] for r in rr]), NE_sd_tasks=np.std([r["NE_mean"] for r in rr]),
                   NE_max_sd_seeds=max(r["NE_sd_seeds"] for r in rr), SE_mean_7tasks=np.mean([r["SE_mean"] for r in rr]),
                   SE_sd_tasks=np.std([r["SE_mean"] for r in rr]), SE_max_sd_seeds=max(r["SE_sd_seeds"] for r in rr),
                   U_mean=np.mean([r["U_mean_NE_graphs"] for r in rr]) if "U_mean_NE_graphs" in rr[0] else None))
wcsv("controls_summary.csv", cs)

# ---------------------------------------------------------------- 2. size dependence
edges = np.quantile(sizes, [0.2, 0.4, 0.6, 0.8]); bins = np.digitize(sizes, edges, right=True)   # 5 quintile bins over test molecules
lab = []
for b in range(5):
    m = sizes[bins == b]; lab.append(f"{m.min()}-{m.max()}")
SUMMARY["size_bins"] = dict(edges=[float(x) for x in edges], labels=lab, n_per_bin=[int((bins == b).sum()) for b in range(5)])
srow = []
for e in EXPL + ["control_gaussian", "control_uniform"]:
    for t in TASKS:
        for b in range(5):
            m = is_ne[t] & (bins == b)
            if e.startswith("control_"):
                x = CTRL_NE[e[8:]][:, m]; k = x.sum(); n = x.size
            else:
                x = PG[t, e]["score"][m]; k = x.sum(); n = len(x)
            lo, hi = wilson(k, n) if not e.startswith("control_") else (np.nan, np.nan)
            srow.append(dict(explainer=e, task=t, size_bin=b, size_range=lab[b], n=int(n), NE=k / n if n else np.nan, ci_lo=lo, ci_hi=hi))
wcsv("size_bins.csv", srow)

def logit(y, X, groups=None):
    try:
        mod = sm.Logit(y, X)
        fit = mod.fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds=dict(groups=groups)) if groups is not None else mod.fit(disp=0, maxiter=200)
        return fit if fit.mle_retvals.get("converged", True) else None
    except Exception:
        return None

lrow = []
for e in EXPL:
    for t in TASKS:
        m = is_ne[t]; y = PG[t, e]["score"][m]; x = sizes[m] / 10.0
        r = dict(explainer=e, task=t, model="per-cell: NE ~ atoms/10", n=int(m.sum()), NE=y.mean(), spearman_rho=spearmanr(x, y)[0] if y.std() > 0 else np.nan)
        fit = logit(y, sm.add_constant(x)) if 0 < y.mean() < 1 else None
        if fit is not None:
            b, se_ = fit.params[1], fit.bse[1]
            r.update(logodds_per_10_atoms=b, ci_lo=b - 1.96 * se_, ci_hi=b + 1.96 * se_, odds_ratio=np.exp(b), p=fit.pvalues[1])
        lrow.append(r)
    # pooled over tasks with task fixed effects; cluster-robust SE by molecule (each molecule appears in up to 7 tasks)
    ys, xs, gs, ts = [], [], [], []
    for ti, t in enumerate(TASKS):
        m = is_ne[t]; ys.append(PG[t, e]["score"][m]); xs.append(sizes[m] / 10.0); gs.append(np.where(m)[0]); ts.append(np.full(m.sum(), ti))
    y = np.concatenate(ys); x = np.concatenate(xs); g = np.concatenate(gs); tt = np.concatenate(ts)
    X = np.column_stack([x] + [(tt == k).astype(float) for k in range(len(TASKS))])
    fit = logit(y, X, groups=g)
    r = dict(explainer=e, task="ALL (task fixed effects, molecule-clustered SE)", model="pooled", n=len(y), NE=y.mean())
    if fit is not None:
        b, se_ = fit.params[0], fit.bse[0]
        r.update(logodds_per_10_atoms=b, ci_lo=b - 1.96 * se_, ci_hi=b + 1.96 * se_, odds_ratio=np.exp(b), p=fit.pvalues[0])
    lrow.append(r)
# Gaussian control reference slope (seed 0)
yc = CTRL_NE["gaussian"][0]; fit = logit(yc, sm.add_constant(sizes / 10.0))
lrow.append(dict(explainer="control_gaussian", task="all molecules (seed 0)", model="reference", n=N, NE=yc.mean(), logodds_per_10_atoms=fit.params[1],
                 ci_lo=fit.params[1] - 1.96 * fit.bse[1], ci_hi=fit.params[1] + 1.96 * fit.bse[1], odds_ratio=np.exp(fit.params[1]), p=fit.pvalues[1]))
q = bh([r.get("p", np.nan) if r["model"] == "per-cell: NE ~ atoms/10" else np.nan for r in lrow])
for r, qq in zip(lrow, q): r["q_BH_42_cells"] = qq
wcsv("size_logit.csv", lrow)

# ---------------------------------------------------------------- 3. distribution diagnostics per cell
drow = []
for e in EXPL:
    for t in TASKS:
        d = PG[t, e]; m = is_ne[t]; s = ~m; z = d["iqr"] == 0
        k1, n1 = d["score"][m & z].sum(), (m & z).sum(); k0, n0 = d["score"][m & ~z].sum(), (m & ~z).sum()
        drow.append(dict(explainer=e, task=t, n_NE=int(m.sum()), NE=d["score"][m].mean(),
                         zero_iqr_frac=z[m].mean(), constant_mask_frac=d["const"][m].mean(), all_zero_mask_frac=float(np.isnan(d["U"][m]).mean()),
                         mean_zero_atom_frac=d["zero_frac"][m].mean(), mean_outlier_atom_frac=(d["n_out"][m] / sizes[m]).mean(),
                         mean_n_outliers_when_failing=d["n_out"][m][d["score"][m] == 0].mean() if (d["score"][m] == 0).any() else np.nan,
                         NE_given_zero_iqr=k1 / n1 if n1 else np.nan, n_zero_iqr=int(n1), NE_given_nonzero_iqr=k0 / n0 if n0 else np.nan,
                         NE_pass_with_constant_mask=int((d["score"][m] * d["const"][m]).sum()),
                         share_of_NE_passes_that_are_constant=float((d["score"][m] * d["const"][m]).sum() / max(d["score"][m].sum(), 1)),
                         mean_cancellation_NE=np.nanmean(d["cancel"][m]) if e in GRAD else np.nan,
                         mean_cancellation_SE=np.nanmean(d["cancel"][s]) if e in GRAD else np.nan,
                         n_SE=int(s.sum()), SE=d["score"][s].mean(), constant_mask_frac_SE=d["const"][s].mean(), SE_exactly_0p5_frac=float((d["score"][s] == 0.5).mean()),
                         mean_distinct_frac_NE=d["distinct_frac"][m].mean(), mean_distinct_frac_SE=d["distinct_frac"][s].mean(),
                         U_mean_NE=np.nanmean(d["U"][m]), U_mean_SE=np.nanmean(d["U"][s]),
                         U_auroc_for_NE_pass=auroc(d["score"][m][~np.isnan(d["U"][m])] == 1, d["U"][m][~np.isnan(d["U"][m])]) if 0 < np.nanmean(d["score"][m]) < 1 else np.nan))
wcsv("cell_diagnostics.csv", drow)

# ---------------------------------------------------------------- 4. composition (adjusted, exploratory)
zs = lambda a: (a - a.mean()) / a.std()
COV = ["n_atoms", "hetero_frac", "n_rings", "aromatic_frac", "n_elements"]
Z = {k: zs(desc[k]) for k in COV}
SUMMARY["descriptor_correlations"] = {f"{a}~{b}": float(np.corrcoef(desc[a], desc[b])[0, 1]) for i, a in enumerate(COV) for b in COV[i + 1:]}
mrow = []
for e in EXPL:
    ys, gs, ts = [], [], []
    for ti, t in enumerate(TASKS):
        m = is_ne[t]; ys.append(PG[t, e]["score"][m]); gs.append(np.where(m)[0]); ts.append(np.full(m.sum(), ti))
    y = np.concatenate(ys); g = np.concatenate(gs); tt = np.concatenate(ts)
    X = np.column_stack([Z[k][g] for k in COV] + [(tt == k).astype(float) for k in range(len(TASKS))])
    fit = logit(y, X, groups=g)
    for j, k in enumerate(COV):
        r = dict(explainer=e, covariate=k, sd_of_covariate=float(desc[k].std()), n=len(y), n_molecules=len(np.unique(g)))
        if fit is not None:
            b, se_ = fit.params[j], fit.bse[j]
            r.update(logodds_per_sd=b, odds_ratio_per_sd=np.exp(b), or_ci_lo=np.exp(b - 1.96 * se_), or_ci_hi=np.exp(b + 1.96 * se_), p=fit.pvalues[j])
        mrow.append(r)
q = bh([r.get("p", np.nan) for r in mrow])
for r, qq in zip(mrow, q): r["q_BH_30_tests"] = qq
wcsv("composition_logit.csv", mrow)
strow = []
for k in ("hetero_frac", "n_rings", "n_hetero"):
    te = np.quantile(desc[k], [1 / 3, 2 / 3]); tb = np.digitize(desc[k], te, right=True)
    for e in EXPL:
        for b in range(3):
            # task-standardised: mean over tasks of the within-task NE in this tertile (tasks with <30 graphs in the stratum are skipped)
            vals = [PG[t, e]["score"][is_ne[t] & (tb == b)].mean() for t in TASKS if (is_ne[t] & (tb == b)).sum() >= 30]
            strow.append(dict(descriptor=k, tertile=b, range=f"{desc[k][tb == b].min():.3g}-{desc[k][tb == b].max():.3g}", explainer=e,
                              NE_task_standardised=np.mean(vals), n_tasks_used=len(vals), n_molecules=int((tb == b).sum())))
wcsv("composition_strata.csv", strow)

# ---------------------------------------------------------------- 5. PGMExplainer structure
prow = []; psz = []
gb = lambda k: 0 if k == 1 else 1 if k <= 5 else 2 if k <= 10 else 3 if k <= 20 else 4
gl = ["1", "2-5", "6-10", "11-20", ">20"]
for e in EXPL:
    for t in TASKS:
        d = PG[t, e]; s = ~is_ne[t]; sc = A[f"score|{t}|{e}"]
        top_hit = []; gt_mean_rank = []
        for i in np.where(s)[0]:
            v = sc[off[i]:off[i + 1]]; g = gtl[t][i]
            top_hit.append(float(g[v == v.max()].any())); gt_mean_rank.append(v[g].mean() - v[~g].mean())
        nc = s & (d["const"] == 0)
        prow.append(dict(explainer=e, task=t, n_SE=int(s.sum()), SE=d["score"][s].mean(), median_n_gt=float(np.median(n_gt[t][s])), mean_gt_frac=float((n_gt[t][s] / sizes[s]).mean()),
                         constant_mask_frac=d["const"][s].mean(), SE_exactly_0p5_frac=float((d["score"][s] == 0.5).mean()), mean_distinct_frac=d["distinct_frac"][s].mean(),
                         mean_top_tie_frac=d["top_tie_frac"][s].mean(), SE_nonconstant_masks=d["score"][nc].mean() if nc.any() else np.nan, n_nonconstant=int(nc.sum()),
                         top_atom_is_gt_frac=float(np.mean(top_hit)), mean_gt_minus_nongt_score=float(np.mean(gt_mean_rank)),
                         mean_zero_atom_frac=d["zero_frac"][s].mean(), U_mean=np.nanmean(d["U"][s])))
        grp = np.array([gb(k) for k in n_gt[t]])
        for b in range(5):
            m = s & (grp == b)
            if m.sum() >= 20:
                x = d["score"][m]; se_ = x.std(ddof=1) / np.sqrt(len(x))
                psz.append(dict(explainer=e, task=t, n_gt_bin=gl[b], n=int(m.sum()), SE=x.mean(), ci_lo=x.mean() - 1.96 * se_, ci_hi=x.mean() + 1.96 * se_))
wcsv("pgm_structure.csv", prow); wcsv("pgm_by_pattern_size.csv", psz)

# ---------------------------------------------------------------- 6. uniformity diagnostic at cell level
urow = []
for e in EXPL:
    for t in TASKS:
        d = PG[t, e]; m = is_ne[t]; s = ~m
        urow.append(dict(kind="explainer", name=e, task=t, NE=d["score"][m].mean(), SE=d["score"][s].mean(), U_NE_graphs=np.nanmean(d["U"][m]), U_SE_graphs=np.nanmean(d["U"][s]),
                         U_undefined_frac=float(np.isnan(d["U"]).mean()), U_median_NE=np.nanmedian(d["U"][m])))
for r in crow:
    if not r["control"].startswith("shuffled_"):
        urow.append(dict(kind="control", name=r["control"], task=r["task"], NE=r["NE_mean"], SE=r["SE_mean"], U_NE_graphs=r["U_mean_NE_graphs"], U_undefined_frac=r["U_undefined_frac"]))
wcsv("uniformity_cells.csv", urow)
ex = [r for r in urow if r["kind"] == "explainer"]
rho, p = spearmanr([r["NE"] for r in ex], [r["U_NE_graphs"] for r in ex])
SUMMARY["uniformity_vs_NE_cell_level"] = dict(n_cells=len(ex), spearman_rho=float(rho), p=float(p))
ex2 = [r for r in ex if r["name"] in GRAD]
rho, p = spearmanr([r["NE"] for r in ex2], [r["U_NE_graphs"] for r in ex2])
SUMMARY["uniformity_vs_NE_cell_level_gradient_only"] = dict(n_cells=len(ex2), spearman_rho=float(rho), p=float(p))

# ---------------------------------------------------------------- 7. molecule-cluster bootstrap of seven-task means and paired gaps
B = 2000; rs = np.random.RandomState(20261202)
NEm = np.full((len(EXPL), len(TASKS), N), np.nan); SEm = NEm.copy()
for ei, e in enumerate(EXPL):
    for ti, t in enumerate(TASKS):
        NEm[ei, ti, is_ne[t]] = PG[t, e]["score"][is_ne[t]]; SEm[ei, ti, ~is_ne[t]] = PG[t, e]["score"][~is_ne[t]]
bn = np.zeros((B, len(EXPL))); bs = np.zeros((B, len(EXPL)))
for b in range(B):
    idx = rs.randint(0, N, N)
    bn[b] = np.nanmean(NEm[:, :, idx], axis=2).mean(1); bs[b] = np.nanmean(SEm[:, :, idx], axis=2).mean(1)
brow = []
pt_n = np.nanmean(NEm, axis=2).mean(1); pt_s = np.nanmean(SEm, axis=2).mean(1); pg = EXPL.index("PGMExplainer")
for ei, e in enumerate(EXPL):
    r = dict(explainer=e, NE_mean_7tasks=pt_n[ei], NE_ci_lo=np.percentile(bn[:, ei], 2.5), NE_ci_hi=np.percentile(bn[:, ei], 97.5),
             SE_mean_7tasks=pt_s[ei], SE_ci_lo=np.percentile(bs[:, ei], 2.5), SE_ci_hi=np.percentile(bs[:, ei], 97.5))
    if ei != pg:
        gdiff = bn[:, pg] - bn[:, ei]
        r.update(gap_PGM_minus_this_NE=pt_n[pg] - pt_n[ei], gap_ci_lo=np.percentile(gdiff, 2.5), gap_ci_hi=np.percentile(gdiff, 97.5))
    brow.append(r)
wcsv("bootstrap_task_means.csv", brow)
SUMMARY["bootstrap"] = dict(resamples=B, unit="molecule (all tasks and explainers of a molecule resampled together)", seed=20261202)
SUMMARY["analysis_wall_seconds"] = time.time() - T0
json.dump(SUMMARY, open(os.path.join(RES, "summary.json"), "w"), indent=1)
print("done", f"{time.time() - T0:.0f}s")
