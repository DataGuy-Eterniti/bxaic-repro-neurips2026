"""Step 3: Phase 4 figures from results/*.csv only. PNG (300 dpi), SVG, PDF + figures/CAPTIONS.md.
Usage: python scripts/p4_figures.py"""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from p4_common import *

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False})
COL = dict(zip(EXPL, ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#D55E00", "#0072B2"]))       # Okabe-Ito
MRK = dict(zip(TASKS, ["o", "s", "^", "D", "v", "P", "X"]))
CL = {"zero": "All-zero", "constant": "Constant", "gaussian": "IID Gaussian", "uniform": "IID uniform", "sparse_bernoulli_0.1": "Sparse (10%)", "single_atom": "Single atom"}
CAP = {}
rd = lambda n: list(csv.DictReader(open(os.path.join(RES, n))))
fl = lambda v: float(v) if v not in ("", None, "nan") else np.nan
SUM = json.load(open(os.path.join(RES, "summary.json")))


def save(fig, name, cap):
    for ext in ("png", "svg", "pdf"): fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig); CAP[name] = cap; print("wrote", name)


CS = {r["control"]: r for r in rd("controls_summary.csv")}
BT = {r["explainer"]: r for r in rd("bootstrap_task_means.csv")}
CD = {(r["task"], r["explainer"]): r for r in rd("cell_diagnostics.csv")}

# ---- Fig 1: controls vs explainers ----------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(wspace=0.25))
names = list(CL) + EXPL
for ax, m in zip(axes, ("NE", "SE")):
    v = [fl(CS[c][f"{m}_mean_7tasks"]) for c in CL] + [fl(BT[e][f"{m}_mean_7tasks"]) for e in EXPL]
    sd = [fl(CS[c][f"{m}_sd_tasks"]) for c in CL] + [np.std([fl(CD[t, e][m]) for t in TASKS]) for e in EXPL]
    x = np.arange(len(names))
    ax.bar(x, v, yerr=sd, color=["#bdbdbd"] * len(CL) + [COL[e] for e in EXPL], edgecolor="black", linewidth=0.4, capsize=1.5,
           error_kw=dict(lw=0.6, capthick=0.6), hatch=None)
    for b in ax.patches[:len(CL)]: b.set_hatch("///")
    for xi, vi, si in zip(x, v, sd): ax.text(xi, vi + si + 0.03, f"{vi:.2f}", ha="center", va="bottom", fontsize=6, rotation=90)
    ax.axvline(len(CL) - 0.5, color="grey", lw=0.6, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([CL[c] for c in CL] + [SHORT[e] for e in EXPL], rotation=55, ha="right")
    ax.set_ylim(0, 1.3); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Node NE (original metric), mean of 7 tasks" if m == "NE" else "Node SE (AUROC), mean of 7 tasks")
    if m == "SE": ax.axhline(0.5, color="grey", lw=0.6, ls=":")
    ax.text(0.25, 1.02, "synthetic controls", transform=ax.transAxes, ha="center", fontsize=7, color="#555555")
    ax.text(0.75, 1.02, "explainers (Phase 3)", transform=ax.transAxes, ha="center", fontsize=7, color="#555555")
save(fig, "p4_fig1_controls", "Original B-XAIC node metrics for attribution vectors that carry no information about the molecule (hatched grey) and "
     "for the six explainers of the reproduction (colour). Left: NE, the fraction of pattern-free molecules with no Tukey 1.5×IQR outlier. "
     "Right: SE, the AUROC against pattern atoms. Bars are means over the seven tasks; error bars are the SD across tasks. Stochastic controls "
     "use 10 seeds (seed-to-seed SD of a task mean is at most 0.04). All-zero, constant and bounded uniform noise pass NE almost always while "
     "scoring SE = 0.5; shuffling an explainer's attributions within each molecule leaves its NE exactly unchanged (not shown).")

# ---- Fig 2: NE vs molecular size ---------------------------------------------------------------------
SB = rd("size_bins.csv"); labs = SUM["size_bins"]["labels"]
def curve(e, t=None):
    out = []
    for b in range(5):
        rr = [r for r in SB if r["explainer"] == e and int(r["size_bin"]) == b and int(r["n"]) >= 20 and (t is None or r["task"] == t)]
        out.append(np.mean([fl(r["NE"]) for r in rr]) if rr else np.nan)
    return np.array(out)
fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.3), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.06, hspace=0.22))
for ax, e in zip(axes.ravel(), EXPL):
    for t in TASKS: ax.plot(range(5), curve(e, t), color="#bbbbbb", lw=0.7, marker=MRK[t], ms=2.5, zorder=1)
    ax.plot(range(5), curve(e), color=COL[e], lw=2, marker="o", ms=4, zorder=3)
    ax.plot(range(5), curve("control_gaussian"), color="black", lw=1, ls="--", zorder=2)
    ax.plot(range(5), curve("control_uniform"), color="black", lw=1, ls=":", zorder=2)
    ax.set_title(SHORT[e]); ax.set_ylim(0, 1.03); ax.set_xticks(range(5)); ax.set_xticklabels(labs, rotation=30, ha="right")
for ax in axes[:, 0]: ax.set_ylabel("NE (original metric)")
axes[1, 1].set_xlabel("Heavy atoms in molecule (quintile bins of the 5,000 test molecules)")
h = [Line2D([0], [0], color="#555555", lw=2, marker="o", ms=4), Line2D([0], [0], color="#bbbbbb", lw=0.7), Line2D([0], [0], color="black", lw=1, ls="--"), Line2D([0], [0], color="black", lw=1, ls=":")]
fig.legend(h, ["Explainer, mean over tasks", "Single task (bins with ≥ 20 molecules)", "IID Gaussian control", "IID uniform control"], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
save(fig, "p4_fig2_ne_vs_size", "NE against molecular size. Molecules are split into quintile bins of heavy-atom count over the 5,000 test molecules; "
     "within each bin NE is computed per task (grey; only bins with at least 20 pattern-free molecules) and averaged over tasks (colour). "
     "Black lines are size-matched synthetic controls on the same molecules (dashed: IID Gaussian; dotted: IID uniform). Associations are "
     "observational: size is correlated with ring count (r = 0.66) and other descriptors.")

# ---- Fig 3: zero-IQR, exact zeros, cancellation ------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), gridspec_kw=dict(wspace=0.12))
spec = [("zero_iqr_frac", "Zero-IQR masks\n(% of pattern-free molecules)", 100, "{:.1f}"), ("mean_zero_atom_frac", "Atoms with attribution\nexactly 0 (%)", 100, "{:.0f}"),
        ("mean_cancellation_NE", "Signed cancellation\nindex (0 to 1)", 1, "{:.2f}")]
for k, (ax, (key, title, mult, fmt)) in enumerate(zip(axes, spec)):
    M = np.array([[fl(CD[t, e][key]) * mult for e in EXPL] for t in TASKS])
    im = ax.imshow(np.ma.masked_invalid(M), cmap="viridis", aspect="auto", vmin=0, vmax=max(np.nanmax(M), 1e-9))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "n/a" if np.isnan(M[i, j]) else fmt.format(M[i, j]), ha="center", va="center", fontsize=6.5,
                    color="black" if (np.isnan(M[i, j]) or M[i, j] > 0.6 * np.nanmax(M)) else "white")
    ax.set_xticks(range(len(EXPL))); ax.set_xticklabels([SHORT[e] for e in EXPL], rotation=55, ha="right")
    ax.set_yticks(range(len(TASKS))); ax.set_yticklabels(TASKS if k == 0 else []); ax.tick_params(length=0); ax.set_title(title, fontsize=7.5)
    for sp in ax.spines.values(): sp.set_visible(False)
save(fig, "p4_fig3_distribution_diagnostics", "Attribution-distribution diagnostics on pattern-free (NE-eligible) test molecules. Left: share of molecules whose "
     "atom scores have zero interquartile range, where any deviating atom is an outlier. Centre: mean share of atoms with an attribution of exactly "
     "zero. Right: signed cancellation index, 1 − Σ_atoms|Σ_features a| / Σ_atoms Σ_features|a|, which is 0 when the feature attributions of each atom share "
     "one sign; not applicable to PGMExplainer, which returns one score per atom. No explainer produced a constant or all-zero mask on any molecule.")

# ---- Fig 4: composition forest -----------------------------------------------------------------------
CM = rd("composition_logit.csv"); covs = ["n_atoms", "hetero_frac", "n_rings", "aromatic_frac", "n_elements"]
cl = {"n_atoms": "Atom count", "hetero_frac": "Heteroatom fraction", "n_rings": "Ring count", "aromatic_frac": "Aromatic-atom fraction", "n_elements": "Distinct elements"}
fig, ax = plt.subplots(figsize=(5.6, 4.2)); y = 0; yt = []; yl = []
for c in covs:
    for e in EXPL:
        r = [q for q in CM if q["covariate"] == c and q["explainer"] == e][0]
        o, lo, hi = fl(r["odds_ratio_per_sd"]), fl(r["or_ci_lo"]), fl(r["or_ci_hi"]); sig = fl(r["q_BH_30_tests"]) < 0.05
        ax.plot([lo, hi], [y, y], color=COL[e], lw=1.2); ax.plot(o, y, marker="o", ms=4, color=COL[e], mfc=COL[e] if sig else "white", mew=0.9)
        y += 1
    yt.append(y - 3.5); yl.append(cl[c]); y += 1.2
ax.axvline(1, color="black", lw=0.6); ax.set_xscale("log"); ax.set_yticks(yt); ax.set_yticklabels(yl); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
ax.set_xlabel("Adjusted odds ratio of passing NE per +1 SD of the descriptor (log scale)")
h = [Line2D([0], [0], color=COL[e], marker="o", ms=4, lw=1.2) for e in EXPL] + [Line2D([0], [0], color="grey", marker="o", mfc="white", ms=4, lw=0)]
ax.legend(h, [SHORT[e] for e in EXPL] + ["open: q ≥ 0.05 (BH, 30 tests)"], loc="lower right", ncol=1)
save(fig, "p4_fig4_composition", "Exploratory association between molecular composition and passing the NE criterion. For each explainer, one logistic "
     "regression of NE on five standardised descriptors with task fixed effects, pooled over the pattern-free molecules of all seven tasks "
     "(22,738 molecule–task pairs from the 5,000 test molecules); points are odds ratios per standard deviation, bars are 95% intervals from "
     "molecule-clustered standard errors, and filled points have Benjamini–Hochberg q < 0.05 over the 30 tests. Descriptors are correlated "
     "(atom count and ring count: r = 0.66) and task labels constrain composition, so these are adjusted associations, not causal effects.")

# ---- Fig 5: joint NE-SE ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(4.4, 4.0))
ax.axhspan(0.45, 0.55, color="#eeeeee", zorder=0); ax.text(0.02, 0.56, "SE ≈ chance", fontsize=6.5, color="#666666")
for e in EXPL:
    for t in TASKS: ax.scatter(fl(CD[t, e]["NE"]), fl(CD[t, e]["SE"]), s=16, marker=MRK[t], color=COL[e], alpha=0.75, linewidths=0, zorder=2)
    ax.scatter(fl(BT[e]["NE_mean_7tasks"]), fl(BT[e]["SE_mean_7tasks"]), s=95, marker="*", color=COL[e], edgecolor="black", linewidths=0.6, zorder=4)
for c in CL:
    ax.scatter(fl(CS[c]["NE_mean_7tasks"]), fl(CS[c]["SE_mean_7tasks"]), s=38, marker="X", color="black", zorder=5)
ax.annotate("Single atom", (fl(CS["single_atom"]["NE_mean_7tasks"]), 0.5), xytext=(2, -13), textcoords="offset points", fontsize=6.5)
ax.annotate("Sparse (10%)", (fl(CS["sparse_bernoulli_0.1"]["NE_mean_7tasks"]), 0.5), xytext=(2, 7), textcoords="offset points", fontsize=6.5)
ax.annotate("IID Gaussian", (fl(CS["gaussian"]["NE_mean_7tasks"]), 0.5), xytext=(-22, -13), textcoords="offset points", fontsize=6.5)
ax.annotate("All-zero, Constant,\nIID uniform", (0.99, 0.5), xytext=(0.86, 0.22), fontsize=6.5, ha="center", arrowprops=dict(arrowstyle="-", lw=0.5))
ax.set_xlim(-0.03, 1.04); ax.set_ylim(0, 1.04); ax.set_xlabel("NE (original metric)"); ax.set_ylabel("SE (AUROC)")
h = [Line2D([0], [0], marker="*", color=COL[e], mec="black", ms=8, lw=0) for e in EXPL] + [Line2D([0], [0], marker="X", color="black", ms=6, lw=0)] + \
    [Line2D([0], [0], marker=MRK[t], color="#777777", ms=4, lw=0) for t in TASKS]
ax.legend(h, [SHORT[e] + " (7-task mean)" for e in EXPL] + ["Synthetic control"] + TASKS, loc="center left", ncol=1, fontsize=6.5, bbox_to_anchor=(1.01, 0.5))
save(fig, "p4_fig5_joint_ne_se", "Joint view of NE and SE. Small markers are the 42 task–explainer cells of the reproduction (marker shape = task, colour = explainer), "
     "stars are seven-task means and black crosses are synthetic controls. An attribution that is uniform and uninformative sits at high NE with "
     "SE = 0.5 (constant, all-zero and IID-uniform controls); an informative one needs SE well above 0.5. PGMExplainer's cells for indole, PAINS, "
     "rings-count and rings-max fall in the same region as the IID-uniform control.")

# ---- Fig 6: PGMExplainer structure -------------------------------------------------------------------
PS = [r for r in rd("pgm_structure.csv") if r["explainer"] == "PGMExplainer"]; PB = [r for r in rd("pgm_by_pattern_size.csv") if r["explainer"] == "PGMExplainer"]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(wspace=0.28))
ax = axes[0]; x = np.arange(len(TASKS)); w = 0.38
ax.bar(x - w / 2, [fl(r["SE"]) for r in PS], w, color=COL["PGMExplainer"], edgecolor="black", linewidth=0.4, label="SE (AUROC)")
ax.bar(x + w / 2, [fl(r["top_atom_is_gt_frac"]) for r in PS], w, color="#56B4E9", edgecolor="black", linewidth=0.4, hatch="//", label="Top-scored atom is a pattern atom")
ax.plot(x, [fl(r["mean_gt_frac"]) for r in PS], color="black", marker="D", ms=3.5, lw=0.8, ls=":", label="Share of atoms in the pattern")
for xi, r in zip(x, PS): ax.text(xi, 1.03, f"{fl(r['median_n_gt']):.0f}", ha="center", fontsize=6.5)
ax.text(-0.6, 1.1, "median pattern size (atoms):", fontsize=6.5, ha="left")
ax.axhline(0.5, color="grey", lw=0.6, ls=":"); ax.set_xticks(x); ax.set_xticklabels(TASKS, rotation=40, ha="right"); ax.set_ylim(0, 1.18); ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.set_ylabel("Fraction (pattern-containing molecules)"); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6.5, ncol=1)
ax = axes[1]; order = ["1", "2-5", "6-10", "11-20", ">20"]
for t in TASKS:
    rr = [r for r in PB if r["task"] == t]
    if rr:
        xs = [order.index(r["n_gt_bin"]) for r in rr]
        ax.errorbar(xs, [fl(r["SE"]) for r in rr], yerr=[[fl(r["SE"]) - fl(r["ci_lo"]) for r in rr], [fl(r["ci_hi"]) - fl(r["SE"]) for r in rr]], marker=MRK[t], ms=4, lw=0.9, capsize=1.5, label=t)
ax.axhline(0.5, color="grey", lw=0.6, ls=":"); ax.set_xticks(range(5)); ax.set_xticklabels(order); ax.set_ylim(0.4, 1.03)
ax.set_xlabel("Ground-truth pattern size (atoms)"); ax.set_ylabel("PGMExplainer SE (mean, 95% CI)"); ax.legend(ncol=2, fontsize=6, loc="upper right")
save(fig, "p4_fig6_pgm_structure", "PGMExplainer on pattern-containing molecules. Left: SE per task (dark blue), share of molecules whose highest-scored atom "
     "belongs to the pattern (hatched) and the share of atoms that belong to the pattern (diamonds, the rate expected from a random choice); numbers "
     "above the bars are the median pattern size. Right: SE stratified by pattern size within each task (strata with at least 20 molecules; "
     "normal-approximation 95% intervals). SE is near 1 for single-atom patterns and near 0.5 once the pattern has six or more atoms, in every task "
     "where both sizes occur. Stratification is observational and does not establish the mechanism.")

# ---- Fig 7: original NE vs uniformity U --------------------------------------------------------------
UC = rd("uniformity_cells.csv")
fig, ax = plt.subplots(figsize=(4.6, 4.0))
for r in UC:
    if r["kind"] == "explainer":
        ax.scatter(fl(r["U_NE_graphs"]), fl(r["NE"]), s=20, marker=MRK[r["task"]], color=COL[r["name"]], alpha=0.85, linewidths=0, zorder=2)
seen = set()
for r in UC:
    if r["kind"] == "control" and r["name"] not in seen and r["name"] != "zero":
        seen.add(r["name"]); rr = [q for q in UC if q["name"] == r["name"]]
        xx, yy = np.mean([fl(q["U_NE_graphs"]) for q in rr]), np.mean([fl(q["NE"]) for q in rr])
        ax.scatter(xx, yy, s=38, marker="X", color="black", zorder=5)
        ax.annotate(CL[r["name"]], (xx, yy), xytext={"constant": (-2, -13), "uniform": (-6, 5)}.get(r["name"], (5, -3)), textcoords="offset points", fontsize=6.5, ha="right" if r["name"] in ("constant", "uniform") else "left")
ax.text(0.98, 0.03, "All-zero control: U undefined, NE = 1", transform=ax.transAxes, ha="right", fontsize=6.5, color="#444444")
ax.set_xlim(0, 1.04); ax.set_ylim(-0.03, 1.05); ax.set_xlabel("Uniformity U (mean over pattern-free molecules)"); ax.set_ylabel("NE (original metric)")
h = [Line2D([0], [0], marker="o", color=COL[e], ms=4.5, lw=0) for e in EXPL] + [Line2D([0], [0], marker="X", color="black", ms=6, lw=0)]
ax.legend(h, [SHORT[e] for e in EXPL] + ["Synthetic control"], loc="upper left", fontsize=6.5)
u = SUM["uniformity_vs_NE_cell_level"]; g = SUM["uniformity_vs_NE_cell_level_gradient_only"]
save(fig, "p4_fig7_ne_vs_uniformity", "Original binary NE against the continuous uniformity diagnostic U proposed here, for the 42 task–explainer cells (marker shape = task) "
     "and the synthetic controls (crosses, means over tasks and seeds). U is the effective fraction of atoms sharing the absolute attribution mass: "
     "1 for a constant mask, 1/n for a single atom, undefined for an all-zero mask. The two measures rank cells differently "
     f"(Spearman ρ = {u['spearman_rho']:.2f} over all 42 cells; ρ = {g['spearman_rho']:.2f} over the 35 gradient cells): NE reflects the presence of tail values, "
     "U the concentration of mass. Neither measures whether an explanation is faithful.")

with open(os.path.join(FIG, "CAPTIONS.md"), "w") as f:
    f.write("# Phase 4 figure captions\n\nGenerated by `scripts/p4_figures.py`.\n")
    for k in sorted(CAP): f.write(f"\n## {k}\n\n{CAP[k]}\n")
