"""Generate all figures from results/*.csv and the saved attribution masks.

Usage (repository root, environment active):
    python scripts/generate_figures.py            # all figures
    python scripts/generate_figures.py --no-mols  # skip Fig. 7 (needs data/explanations.sdf + masks)
Every figure is written to figures/ as PNG (300 dpi), SVG and PDF; captions go to figures/CAPTIONS.md.
All plotted numbers are read from results/ (measured) or scripts/common.py (published); none are typed in here.
"""
import csv, gzip, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import *

FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42,
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
})
# Okabe-Ito colour-blind-safe palette
C_PUB, C_REP, C_NE, C_SE = "#0072B2", "#E69F00", "#009E73", "#D55E00"
C_AGG = {"signed_sum": "#E69F00", "abs_of_sum": "#56B4E9", "sum_of_abs": "#CC79A7"}
SHORT = {"Saliency": "Saliency", "Deconvolution": "Deconv.", "InputXGradient": "Input×Grad", "GuidedBackprop": "GuidedBP",
         "IntegratedGradients": "IntegGrad", "PGMExplainer": "PGMExpl."}
CAPTIONS = {}


def read(name):
    return list(csv.DictReader(open(os.path.join(RESULTS, name))))


def save(fig, name, caption):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    CAPTIONS[name] = caption
    print("wrote", name)


R = [r for r in read("results.csv") if r["status"] == "ok"]
S = read("summary.csv")
G = {(r["task"], r["explainer"]): r for r in R}
EX = [s["explainer"] for s in S if int(s["n_tasks"]) == 7]          # explainers with all seven tasks
has_pgm = "PGMExplainer" in EX
pgm_note = "" if has_pgm else " PGMExplainer is omitted because its seven-task run is not complete."


# ---- Fig. 1 / 2: published vs reproduced bars -----------------------------------------------
def bars(metric, name, pub, pub_src):
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    x = np.arange(len(EX)); w = 0.38
    sm = {s["explainer"]: s for s in S}
    pm = [pub[e][0] for e in EX]; ps = [pub[e][1] for e in EX]
    rm = [float(sm[e][f"{metric}_mean"]) for e in EX]; rs = [float(sm[e][f"{metric}_sd_pop"]) for e in EX]
    kw = dict(capsize=2, error_kw=dict(lw=0.7, capthick=0.7), edgecolor="black", linewidth=0.4)
    b1 = ax.bar(x - w / 2, pm, w, yerr=ps, color=C_PUB, label=f"Published ({pub_src})", **kw)
    b2 = ax.bar(x + w / 2, rm, w, yerr=rs, color=C_REP, label="Reproduced (this work)", hatch="//", **kw)
    for bx, v, s in list(zip(x - w / 2, pm, ps)) + list(zip(x + w / 2, rm, rs)):
        ax.text(bx, min(v + s, 1.12) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[e] for e in EX])
    full = "null-explanation score (NE)" if metric == "NE" else "subgraph-explanation AUROC (SE)"
    ax.set_ylabel(f"Node {full}\nmean over 7 tasks"); ax.set_ylim(0, 1.25); ax.set_yticks(np.arange(0, 1.01, 0.2))
    if metric == "SE":
        ax.axhline(0.5, color="grey", lw=0.6, ls=":"); ax.text(len(EX) - 0.5, 0.505, "chance", fontsize=6.5, color="grey", ha="right", va="bottom")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.14))
    what = ("fraction of pattern-free test molecules whose atom attributions contain no Tukey 1.5×IQR outlier"
            if metric == "NE" else "per-molecule AUROC of atom attributions against the ground-truth pattern atoms")
    save(fig, name, f"Published versus reproduced node-level {metric} for the GIN model. {metric} is the {what}. "
         f"Bars are the mean over the seven B-XAIC tasks; error bars are the standard deviation across tasks "
         f"(population SD for the reproduction). Published values are from {pub_src} of arXiv:2505.22252v2. "
         f"Reproduced values use the authors' checkpoints, split 0, and their evaluation script unchanged.{pgm_note}")


bars("NE", "fig1_ne_published_vs_reproduced", T10, "Table 10, 1.5×IQR")
bars("SE", "fig2_se_published_vs_reproduced", {e: (T4[e][2], T4[e][3]) for e in T4}, "Table 4")


# ---- Fig. 3 / 4: task x explainer heatmaps ---------------------------------------------------
def heat(metric, name):
    ex = [e for e in EXPL if all((t, e) in G for t in TASKS)]
    M = np.array([[float(G[t, e][metric]) for e in ex] for t in TASKS])
    fig, ax = plt.subplots(figsize=(0.95 * len(ex) + 1.9, 3.3))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] < 0.6 else "black")
    ax.set_xticks(range(len(ex))); ax.set_xticklabels([SHORT[e] for e in ex])
    ax.set_yticks(range(len(TASKS))); ax.set_yticklabels([f"{t}  (n={int(G[t, ex[0]]['n_' + metric]):,})" for t in TASKS])
    ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("NE (fraction without outliers)" if metric == "NE" else "SE (mean AUROC)")
    ax.set_title(f"Reproduced node {metric} per task (GIN, split 0)")
    extra = (" Values below 0.5 mean the ground-truth atoms are ranked below the remaining atoms." if metric == "SE"
             else " rings-count has only 76 pattern-free test molecules, so its NE is less precise.")
    save(fig, name, f"Reproduced node-level {metric} for every task and explainer (this work; 5,000 test molecules per task, "
         f"n = number of molecules entering the {metric} mean). Scores come from the authors' evaluation script with the "
         f"signed feature-sum reduction.{extra}")


heat("NE", "fig3_ne_heatmap")
heat("SE", "fig4_se_heatmap")

# ---- Fig. 5: deviations (reproduced - published) --------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True, gridspec_kw=dict(wspace=0.08))
sm = {s["explainer"]: s for s in S}
x = np.arange(len(EX)); w = 0.38
panels = [("All 7 tasks (Tables 10 and 4)", [float(sm[e]["dev_NE_T10"]) for e in EX], [float(sm[e]["dev_SE_T4"]) for e in EX])]
for t in ("PAINS", "rings-max"):
    panels.append((f"{t} (Table 15)", [float(G[t, e]["dev_T15_NE"]) if G[t, e]["dev_T15_NE"] else np.nan for e in EX],
                   [float(G[t, e]["dev_T15_SE"]) if G[t, e]["dev_T15_SE"] else np.nan for e in EX]))
for ax, (title, dne, dse) in zip(axes, panels):
    ax.bar(x - w / 2, dne, w, color=C_NE, edgecolor="black", linewidth=0.4, label="NE")
    ax.bar(x + w / 2, dse, w, color=C_SE, edgecolor="black", linewidth=0.4, hatch="//", label="SE")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[e] for e in EX], rotation=40, ha="right"); ax.set_title(title)
    ax.yaxis.grid(True, lw=0.3, color="#cccccc"); ax.set_axisbelow(True)
axes[0].set_ylabel("Reproduced − published"); axes[0].legend(loc="lower left")
save(fig, "fig5_deviations", "Deviation of the reproduced node scores from the published ones (reproduced minus published). "
     "Left: seven-task means against Table 10 (NE, 1.5×IQR) and Table 4 (SE). Centre and right: the two tasks for which the "
     "paper tabulates per-task values (Table 15, 'all' rows; two-decimal precision). Zero means exact agreement." + pgm_note)

# ---- Fig. 6: checkpoint F1 parity -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.6, 3.5))
st = np.array([float(G[t, "Saliency"]["f1_stored"]) for t in TASKS]); rc = np.array([float(G[t, "Saliency"]["f1_recomputed"]) for t in TASKS])
lo = 0.925
ax.plot([lo, 1.005], [lo, 1.005], color="grey", lw=0.7, ls="--", zorder=1, label="y = x")
ax.scatter(st, rc, s=28, color=C_REP, edgecolor="black", linewidth=0.5, zorder=3, label="GIN checkpoint (one per task)")
top = [t for t, a in zip(TASKS, st) if a > 0.995]
for t, a, b in zip(TASKS, st, rc):
    if t not in top:
        ax.annotate(f"{t} ({a:.4f})", (a, b), xytext=(7, -3), textcoords="offset points", fontsize=7)
ax.annotate(", ".join(top) + f"\n({min(a for a in st if a > 0.995):.4f}–{st.max():.4f})", (0.9995, 0.9995), xytext=(-78, -30),
            textcoords="offset points", fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5, color="black"))
ax.set_xlim(lo, 1.005); ax.set_ylim(lo, 1.005); ax.set_aspect("equal")
ax.set_xlabel("Weighted F1 stored in checkpoint"); ax.set_ylabel("Weighted F1 recomputed (split-0 test set)")
ax.legend(loc="upper left")
ax.text(0.97, 0.05, f"max |difference| = {np.abs(st - rc).max():.1e}", transform=ax.transAxes, ha="right", fontsize=7)
save(fig, "fig6_f1_parity", "Checkpoint integrity: weighted F1 stored in each of the seven released GIN checkpoints against the "
     "value recomputed here from the model's predictions on the 5,000 split-0 test molecules. All points lie on the identity "
     "line, confirming that data, split and weights match the authors'.")

# ---- Fig. 8: aggregation sensitivity ----------------------------------------------------------
if os.path.exists(os.path.join(RESULTS, "sensitivity_summary.csv")):
    Q = {(q["explainer"], q["aggregation"]): q for q in read("sensitivity_summary.csv")}
    aggs = ["signed_sum", "abs_of_sum", "sum_of_abs"]
    lab = {"signed_sum": "Signed feature sum (authors' evaluator; primary)", "abs_of_sum": "|feature sum|", "sum_of_abs": "Sum of |feature attributions|"}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw=dict(wspace=0.22))
    x = np.arange(len(GRAD)); w = 0.26
    for ax, metric in zip(axes, ("NE", "SE")):
        for k, a in enumerate(aggs):
            v = [float(Q[e, a][f"{metric}_mean"]) for e in GRAD]; s = [float(Q[e, a][f"{metric}_sd_pop"]) for e in GRAD]
            ax.bar(x + (k - 1) * w, v, w, yerr=s, color=C_AGG[a], edgecolor="black", linewidth=0.4, capsize=1.5,
                   error_kw=dict(lw=0.6, capthick=0.6), hatch=["", "//", ".."][k])
        pub = [float(Q[e, "signed_sum"][f"paper_{metric}"]) for e in GRAD]
        for xi, p in zip(x, pub):
            ax.plot([xi - 1.6 * w, xi + 1.6 * w], [p, p], color="black", lw=1.3, zorder=5)
        ax.set_xticks(x); ax.set_xticklabels([SHORT[e] for e in GRAD], rotation=25, ha="right")
        ax.set_ylim(0, 1.1); ax.set_ylabel(f"Node {metric}, mean over 7 tasks")
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=C_AGG[a], edgecolor="black", linewidth=0.4, hatch=["", "//", ".."][k]) for k, a in enumerate(aggs)]
    h.append(Line2D([0], [0], color="black", lw=1.3))
    fig.legend(h, [lab[a] for a in aggs] + ["Published (Tables 10 and 4)"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.09))
    save(fig, "fig8_aggregation_sensitivity", "Sensitivity analysis, not the primary reproduction: effect of how the per-feature "
         "attribution matrix (atoms × 11 one-hot features) is reduced to one score per atom. The signed feature sum is what the "
         "authors' evaluation script does and is the primary result; the two absolute-value reductions are alternatives computed "
         "from the same saved masks. Bars are seven-task means, error bars the population SD across tasks, and black lines the "
         "published values. No single reduction matches the published NE and SE for all five explainers.")

# ---- Fig. 7: molecular attribution examples ---------------------------------------------------
if "--no-mols" not in sys.argv:
    import torch
    from rdkit import Chem
    from rdkit.Chem import AllChem
    use_upstream()
    from evaluate_explanations import no_outliers
    task = "PAINS"
    ex_list = [e for e in EXPL if os.path.exists(os.path.join(OUT, f"{task}_{e}.pt"))]
    expl = {e: torch.load(os.path.join(OUT, f"{task}_{e}.pt"), weights_only=False)["explanations"] for e in ex_list}
    pg = {}
    with gzip.open(os.path.join(RESULTS, "per_graph_scores.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            if r["task"] == task: pg[r["explainer"], int(r["test_position"])] = r
    base = expl["Saliency"]
    # deterministic selection rule: first correctly classified test molecule of each class with 18-28 atoms
    def pick(label):
        for pos, e in enumerate(base):
            r = pg["Saliency", pos]
            if int(r["y"]) == label and r["y"] == r["pred"] and 18 <= e.x.shape[0] <= 28 and r["kind"] == ("SE" if label else "NE"):
                return pos
    chosen = [pick(1), pick(0)]
    split = [r["split_0"] for r in csv.DictReader(open(os.path.join(UPSTREAM, "data", "data.csv")))]
    test_idx = [i for i, s in enumerate(split) if s == "test"]
    suppl = Chem.SDMolSupplier(os.path.join(UPSTREAM, "data", "explanations.sdf"))
    cols = ["Ground truth"] + ex_list
    fig, axes = plt.subplots(2, len(cols), figsize=(1.45 * len(cols), 3.6), gridspec_kw=dict(wspace=0.02, hspace=0.12))
    cmap = plt.get_cmap("PuOr_r")
    info = []
    for row, pos in enumerate(chosen):
        mol = Chem.Mol(suppl[test_idx[pos]]); AllChem.Compute2DCoords(mol)
        xy = np.array([[mol.GetConformer().GetAtomPosition(i).x, mol.GetConformer().GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
        assert len(xy) == base[pos].x.shape[0]
        gt = base[pos].gt_node_mask.numpy().astype(bool)
        info.append((pos, test_idx[pos], Chem.MolToSmiles(mol)))
        for col, name in enumerate(cols):
            ax = axes[row, col]; ax.set_aspect("equal"); ax.axis("off")
            for b in mol.GetBonds():
                i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                ax.plot(xy[[i, j], 0], xy[[i, j], 1], color="#555555", lw=1.6 if b.GetBondTypeAsDouble() > 1 else 0.8, zorder=1)
            if name == "Ground truth":
                fc = [C_SE if g else "#e6e6e6" for g in gt]; ec = ["black"] * len(gt); lw = [0.4] * len(gt); sub = "pattern atoms" if gt.any() else "no pattern"
            else:
                m = torch.nan_to_num(expl[name][pos].node_mask.detach()).float()
                v = (m.sum(-1) if m.dim() == 2 else m).numpy()
                sc = np.abs(v).max() or 1.0
                fc = [cmap(0.5 + 0.5 * a / sc) for a in v]
                q1, q3 = np.quantile(v, 0.25), np.quantile(v, 0.75); out = (v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))
                ec = ["#d00000" if o else "black" for o in out]; lw = [1.4 if o else 0.4 for o in out]
                r = pg[name, pos]; sub = f"{r['kind']} = {float(r['score']):.2f}"
            ax.scatter(xy[:, 0], xy[:, 1], s=70, c=fc, edgecolors=ec, linewidths=lw, zorder=2)
            for a in mol.GetAtoms():
                if a.GetSymbol() != "C":
                    ax.text(xy[a.GetIdx(), 0], xy[a.GetIdx(), 1], a.GetSymbol(), ha="center", va="center", fontsize=5, zorder=3)
            pad = 1.0; ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad); ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
            if row == 0: ax.set_title(SHORT.get(name, name), fontsize=8)
            ax.text(0.5, -0.04, sub, transform=ax.transAxes, ha="center", va="top", fontsize=6.5)
    axes[0, 0].text(-0.08, 0.5, "PAINS present", transform=axes[0, 0].transAxes, rotation=90, ha="right", va="center", fontsize=8)
    axes[1, 0].text(-0.08, 0.5, "PAINS absent", transform=axes[1, 0].transAxes, rotation=90, ha="right", va="center", fontsize=8)
    cax = fig.add_axes([0.33, 0.01, 0.34, 0.025])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-1, 1), cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("Atom attribution ÷ max |attribution| in the molecule", fontsize=7); cb.ax.tick_params(labelsize=6.5); cb.outline.set_linewidth(0.4)
    json.dump([dict(test_position=p, dataset_index=d, smiles=s) for p, d, s in info], open(os.path.join(RESULTS, "fig7_molecules.json"), "w"), indent=1)
    save(fig, "fig7_molecular_attributions", "Atom attributions for two PAINS test molecules, drawn from the saved masks of this "
         "reproduction (GIN, split 0). Top: a molecule containing a PAINS alert, with ground-truth atoms in orange and the "
         "per-molecule SE (AUROC) under each panel. Bottom: a molecule without the pattern, where the ideal explanation is uniform; "
         "atoms flagged as Tukey 1.5×IQR outliers have a thick red outline, and NE = 1 only when there are none. Colours show the "
         "signed feature-sum attribution scaled by the largest absolute value in that molecule (PGMExplainer: 1 − p-value). "
         "Molecules are the first correctly classified test molecule of each class with 18–28 atoms "
         f"(test positions {info[0][0]} and {info[1][0]}); thick bonds are double, triple or aromatic.")

with open(os.path.join(FIG, "CAPTIONS.md"), "w") as f:
    f.write("# Figure captions\n\nGenerated by `scripts/generate_figures.py`; do not edit by hand.\n")
    for k in sorted(CAPTIONS):
        f.write(f"\n## {k}\n\n{CAPTIONS[k]}\n")
