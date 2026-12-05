"""Phase 5E-V: publication-quality cross-environment figures."""

import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, ListedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "modal_app/results/phase5e"
OUT = DATA / "figures"
OUT.mkdir(parents=True, exist_ok=True)

with (DATA / "cross_environment_comparison.csv").open(
    encoding="utf-8-sig"
) as f:
    rows = list(csv.DictReader(f))

summary = json.loads(
    (DATA / "validation_summary.json").read_text(
        encoding="utf-8-sig"
    )
)

TASKS = [
    "B", "P", "X", "indole",
    "PAINS", "rings-count", "rings-max"
]

METHODS = [
    "Saliency", "Deconvolution", "InputXGradient",
    "GuidedBackprop", "IntegratedGradients", "PGMExplainer"
]

SHORT = [
    "Saliency", "Deconv.", "Input x Grad",
    "GuidedBP", "IntegGrad", "PGMExpl."
]

COLORS = [
    "#E69F00", "#56B4E9", "#009E73",
    "#CC79A7", "#D55E00", "#0072B2"
]

COL = dict(zip(METHODS, COLORS))

R = {
    (r["task"], r["explainer"]): r
    for r in rows
}

expected = {
    (t, e) for t in TASKS for e in METHODS
}

assert len(rows) == 42
assert set(R) == expected

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

CAPTIONS = {}

def save(fig, name, caption):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")

    plt.close(fig)
    CAPTIONS[name] = caption
    print("Generated:", name)

def values(metric, environment, method=None):
    selected = [
        r for r in rows
        if method is None or r["explainer"] == method
    ]
    return np.array([
        float(r[f"{environment}_{metric}"])
        for r in selected
    ])

def legend_handles():
    return [
        Line2D(
            [0], [0], marker="o", linestyle="none",
            color=COL[e], label=s, markersize=6
        )
        for e, s in zip(METHODS, SHORT)
    ]

# Figure 16: identity-line agreement
fig, axes = plt.subplots(
    1, 2, figsize=(9, 4.5),
    constrained_layout=True
)

for ax, m in zip(axes, ("NE", "SE")):
    for e in METHODS:
        ax.scatter(
            values(m, "lor", e),
            values(m, "modal", e),
            color=COL[e], s=38,
            alpha=0.85, edgecolors="white",
            linewidths=0.4
        )

    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlim=(0, 1.03), ylim=(0, 1.03))
    ax.set_aspect("equal")
    ax.set_xlabel(f"Lor {m}")
    ax.set_ylabel(f"Modal {m}")

    stats = summary["overall"][m]

    ax.set_title(f"{m}: cross-environment agreement")

    ax.text(
        0.04, 0.95,
        f"n = 42\nMAE = {stats['MAE']:.6f}\n"
        f"RMSE = {stats['RMSE']:.6f}",
        transform=ax.transAxes, va="top",
        fontsize=9
    )

axes[0].legend(
    handles=legend_handles(),
    loc="lower right", fontsize=8
)

save(
    fig, "p5_fig16_parity",
    "Lor versus Modal aggregate scores across 42 cells. "
    "Dashed lines indicate numerical identity. Modal scores "
    "are available to four decimal places."
)

# Figure 17: signed residual heatmaps
fig, axes = plt.subplots(
    1, 2, figsize=(12, 5),
    constrained_layout=True
)

limit = max(
    abs(float(r[f"delta_{m}"]))
    for r in rows for m in ("NE", "SE")
) * 100

for ax, m in zip(axes, ("NE", "SE")):
    matrix = np.array([
        [100 * float(R[t, e][f"delta_{m}"])
         for e in METHODS]
        for t in TASKS
    ])

    im = ax.imshow(
        matrix, cmap="RdBu_r", aspect="auto",
        norm=TwoSlopeNorm(
            vmin=-limit, vcenter=0, vmax=limit
        )
    )

    for i in range(7):
        for j in range(6):
            val = matrix[i, j]
            ax.text(
                j, i, f"{val:+.3f}",
                ha="center", va="center",
                fontsize=7,
                color="white" if abs(val) > limit*0.6
                else "black"
            )

    ax.set_xticks(range(6), SHORT, rotation=45, ha="right")
    ax.set_yticks(range(7), TASKS)
    ax.set_title(f"{m} signed differences")
    ax.tick_params(length=0)

fig.colorbar(
    im, ax=axes,
    label="Modal minus Lor (percentage points)",
    shrink=0.85
)

save(
    fig, "p5_fig17_residual_heatmaps",
    "Signed aggregate differences in percentage points. "
    "Both panels use the same symmetric color scale. "
    "Deconvolution accounts for most observed differences."
)

# Figure 18: four-decimal reproducibility matrix
fig, ax = plt.subplots(
    figsize=(11, 4.8),
    constrained_layout=True
)

matrix = np.array([
    [
        R[t, e][f"match_4dp_{m}"].lower() == "true"
        for t in TASKS for m in ("NE", "SE")
    ]
    for e in METHODS
], dtype=int)

ax.imshow(
    matrix, aspect="auto",
    cmap=ListedColormap(["#E69F00", "#009E73"]),
    vmin=0, vmax=1
)

for i in range(6):
    for j in range(14):
        ax.text(
            j, i,
            "Yes" if matrix[i, j] else "No",
            ha="center", va="center",
            color="white" if matrix[i, j] else "black",
            fontsize=8
        )

ax.set_xticks(
    range(14),
    [f"{t}\n{m}" for t in TASKS for m in ("NE", "SE")],
    fontsize=8
)

ax.set_yticks(range(6), SHORT)

for j in range(2, 14, 2):
    ax.axvline(j-0.5, color="white", linewidth=2)

ax.set_title(
    f"Four-decimal agreement: {matrix.sum()}/84 comparisons"
)

ax.tick_params(length=0)

save(
    fig, "p5_fig18_agreement_matrix",
    "Four-decimal agreement for both metrics across all "
    "42 experimental combinations. Agreement is based on "
    "rounded aggregate values, not per-graph identity."
)

# Figure 19: method-specific numerical error
fig, ax = plt.subplots(
    figsize=(9, 4.6),
    constrained_layout=True
)

by = {
    (r["explainer"], r["metric"]): r
    for r in summary["by_explainer"]
}

x = np.arange(6)

for m, shift, color in [
    ("NE", -0.19, "#0072B2"),
    ("SE", 0.19, "#D55E00")
]:
    ax.bar(
        x + shift,
        [by[e, m]["MAE"] for e in METHODS],
        width=0.35, color=color, label=m
    )

ax.set_yscale("log")
ax.set_ylabel("Mean absolute error (log scale)")
ax.set_xticks(x, SHORT, rotation=25, ha="right")
ax.set_title("Method-specific numerical discrepancies")
ax.axhline(
    0.00005, color="grey", linestyle=":",
    label="Half of one 4dp reporting unit"
)
ax.legend()
ax.grid(axis="y", alpha=0.2)

save(
    fig, "p5_fig19_error_profile",
    "Mean absolute aggregate error across the seven tasks "
    "for each explainer. The logarithmic axis makes small "
    "differences visible. The dotted line is a reporting "
    "resolution reference, not an equivalence threshold."
)

# Figure 20: Bland-Altman-style descriptive agreement
fig, axes = plt.subplots(
    1, 2, figsize=(10, 4.6),
    constrained_layout=True
)

for ax, m in zip(axes, ("NE", "SE")):
    a = values(m, "lor")
    b = values(m, "modal")
    d = (b-a)*100
    bias = d.mean()
    sd = d.std(ddof=1)

    for e in METHODS:
        u = values(m, "lor", e)
        v = values(m, "modal", e)

        ax.scatter(
            (u+v)/2, (v-u)*100,
            color=COL[e], s=35, alpha=0.85
        )

    ax.axhline(bias, color="black")
    ax.axhline(bias+1.96*sd, color="grey", linestyle="--")
    ax.axhline(bias-1.96*sd, color="grey", linestyle="--")
    ax.axhline(0, color="grey", linestyle=":")

    ax.set_xlabel(f"Mean {m} across environments")
    ax.set_ylabel("Difference (percentage points)")
    ax.set_title(f"{m}: descriptive agreement")

    ax.text(
        0.03, 0.97, f"Mean bias = {bias:+.5f} pp",
        transform=ax.transAxes, va="top",
        fontsize=8
    )

axes[0].legend(
    handles=legend_handles(),
    fontsize=7, loc="lower left"
)

save(
    fig, "p5_fig20_bland_altman",
    "Bland-Altman-style descriptive plots of the 42 cells "
    "per metric. Dashed lines show mean difference plus or "
    "minus 1.96 sample standard deviations. Shared tasks "
    "and explainers induce dependence; these are descriptive "
    "limits, not inferential or clinical equivalence bounds."
)

# Figure 21: PGMExplainer comparison
fig, axes = plt.subplots(
    1, 2, figsize=(10, 4.6),
    constrained_layout=True
)

x = np.arange(7)
lor_file = ROOT / "results/results.csv"

with lor_file.open(encoding="utf-8-sig") as f:
    published_rows = {
        (r["task"], r["explainer"]): r
        for r in csv.DictReader(f)
    }

for ax, m in zip(axes, ("NE", "SE")):
    a = np.array([
        float(R[t, "PGMExplainer"][f"lor_{m}"])
        for t in TASKS
    ])

    b = np.array([
        float(R[t, "PGMExplainer"][f"modal_{m}"])
        for t in TASKS
    ])

    ax.plot(
        x, a, marker="o", color="#0072B2",
        linewidth=1.8, label="Lor"
    )

    ax.scatter(
        x, b, marker="x", color="#D55E00",
        s=65, linewidths=1.6,
        label="Modal", zorder=4
    )

    pub = []

    for t in TASKS:
        r = published_rows.get((t, "PGMExplainer"), {})
        try:
            pub.append(float(r[f"paper_T15_{m}"]))
        except (KeyError, TypeError, ValueError):
            pub.append(np.nan)

    if np.isfinite(pub).any():
        ax.plot(
            x, pub, marker="s", color="#777777",
            linestyle="--", label="Paper Table 15"
        )

    if m == "SE":
        ax.axhline(
            0.5, color="black", linestyle=":",
            label="Chance AUROC"
        )

    ax.set_ylim(0, 1.06)
    ax.set_xticks(x, TASKS, rotation=35, ha="right")
    ax.set_ylabel(m)
    ax.set_title(f"PGMExplainer: {m}")
    ax.legend(fontsize=8)

save(
    fig, "p5_fig21_pgm_consistency",
    "Task-specific PGMExplainer agreement across Lor and "
    "Modal, with published Table 15 scores where available. "
    "The SE chance reference is AUROC = 0.5. High NE does "
    "not establish faithful structural explanations."
)

# Generate reproducible documentation.
lines = [
    "# Phase 5E-V: Scientific Figures",
    "",
    "Molecular AI Dynamics and Attribution Uniformity Evaluation",
    "",
    "All plots are generated from the verified Phase 5E "
    "aggregate comparison outputs.",
    "",
]

for name, caption in CAPTIONS.items():
    lines.extend([
        f"## {name}",
        "",
        f"![{name}]({name}.png)",
        "",
        caption,
        "",
        f"[SVG]({name}.svg) | [PDF]({name}.pdf)",
        "",
    ])

(OUT / "CAPTIONS.md").write_text(
    "\n".join(lines), encoding="utf-8"
)

manifest = {
    "phase": "5E-V",
    "n_figures": len(CAPTIONS),
    "formats": ["png", "svg", "pdf"],
    "png_dpi": 300,
    "source": "Phase 5E aggregate comparison",
    "full_precision_parity_verified": False,
    "per_graph_parity_verified": False,
    "files": sorted(
        p.name for p in OUT.iterdir()
        if p.suffix in (".png", ".svg", ".pdf")
    )
}

(OUT / "figure_manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

print(json.dumps(manifest, indent=2))
print("Scientific figures saved to:", OUT)