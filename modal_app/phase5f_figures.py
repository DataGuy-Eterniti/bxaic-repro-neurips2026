"""Phase 5F-D: paired cross-environment robustness figures."""

import csv
import gzip
import json
import hashlib
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "modal_app/results/phase5f"

delivery = json.loads(
    (BASE / "latest_delivery.json").read_text()
)

prefix = delivery["archive_sha256"][:12]

VALIDATED = BASE / f"validated_{prefix}"

LOR = ROOT / "experiments/robustness/results"
MODAL = VALIDATED / "robustness_results"

OUT = BASE / "comparative_figures"
OUT.mkdir(parents=True, exist_ok=True)

TASKS = [
    "B", "P", "X", "indole",
    "PAINS", "rings-count", "rings-max",
]

METHODS = [
    "Saliency", "Deconvolution",
    "InputXGradient", "GuidedBackprop",
    "IntegratedGradients", "PGMExplainer",
]

SHORT = [
    "Saliency", "Deconv.",
    "Input x Grad", "GuidedBP",
    "IntegGrad", "PGMExpl.",
]

BLUE = "#0072B2"
ORANGE = "#D55E00"

COLORS = [
    "#E69F00", "#56B4E9", "#009E73",
    "#CC79A7", "#D55E00", "#0072B2",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

CAP = {}

def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def number(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan

def save(fig, name, caption):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    CAP[name] = caption
    print("Generated:", name, flush=True)

def index(rows, fields):
    out = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        if key in out:
            raise ValueError(f"Duplicate key: {key}")
        out[key] = row
    return out

def paired(name, fields):
    a = index(read(LOR / name), fields)
    b = index(read(MODAL / name), fields)
    if set(a) != set(b):
        raise ValueError(f"Alignment mismatch: {name}")
    return a, b

# Figure 29: synthetic controls

controls = [
    "zero", "constant", "gaussian",
    "uniform", "sparse_bernoulli_0.1",
    "single_atom",
]

labels = [
    "All-zero", "Constant", "Gaussian",
    "Uniform", "Sparse 10%", "Single atom",
]

a, b = paired(
    "controls_summary.csv", ["control"]
)

fig, axes = plt.subplots(
    1, 2, figsize=(10, 4.5),
    constrained_layout=True,
)

x = np.arange(len(controls))

for ax, m in zip(axes, ("NE", "SE")):
    key = f"{m}_mean_7tasks"

    ax.bar(
        x - 0.18,
        [number(a[c,][key]) for c in controls],
        width=0.35, color=BLUE, label="Lor",
    )

    ax.bar(
        x + 0.18,
        [number(b[c,][key]) for c in controls],
        width=0.35, color=ORANGE,
        label="Modal",
    )

    if m == "SE":
        ax.axhline(
            0.5, color="grey", ls="--",
            label="Chance AUROC",
        )

    ax.set_xticks(x, labels, rotation=40, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(m)
    ax.set_title(f"{m}: synthetic attribution controls")
    ax.legend(fontsize=8)

save(
    fig, "p5_fig29_control_agreement",
    "Synthetic attribution controls averaged over seven "
    "tasks in both environments. Identical seeded controls "
    "test computational consistency, not independent "
    "biological generalization."
)

# Figure 30: molecular size profiles

a, b = paired(
    "size_bins.csv",
    ["explainer", "task", "size_bin"],
)

fig, axes = plt.subplots(
    2, 3, figsize=(11, 6.2),
    sharex=True, sharey=True,
    constrained_layout=True,
)

for ax, e, short in zip(axes.flat, METHODS, SHORT):

    for data, label, color, style in [
        (a, "Lor", BLUE, "-"),
        (b, "Modal", ORANGE, "--"),
    ]:
        vals = []

        for k in range(5):
            subset = [
                number(data[e, t, str(k)]["NE"])
                for t in TASKS
                if (e, t, str(k)) in data
                and int(data[e, t, str(k)]["n"]) >= 20
            ]
            vals.append(
                np.mean(subset) if subset else np.nan
            )

        ax.plot(
            range(5), vals,
            marker="o", ms=4,
            color=color, ls=style,
            label=label,
        )

    ax.set_title(short)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(
        range(5),
        ["7-23", "24-27", "28-32", "33-38", "39-499"],
        rotation=30, ha="right",
    )

    ax.grid(alpha=0.15)

axes[0, 0].legend(fontsize=8)
fig.supxlabel("Molecular atom-count bin")
fig.supylabel("Mean NE across eligible tasks")

save(
    fig, "p5_fig30_size_profiles",
    "NE profiles across molecular size bins. Task-bin "
    "combinations with fewer than 20 eligible molecules "
    "are excluded, following the original robustness "
    "visualization convention."
)

# Figure 31: paired molecular uniformity

a, b = paired(
    "per_graph_diagnostics.csv.gz",
    ["task", "explainer", "test_position"],
)

assert len(a) == 210000

fig, axes = plt.subplots(
    2, 3, figsize=(11, 7),
    constrained_layout=True,
)

uniformity_summary = []

for ax, e, short in zip(axes.flat, METHODS, SHORT):

    keys = [k for k in a if k[1] == e]

    u = np.array([
        number(a[k]["uniformity_U"]) for k in keys
    ])

    v = np.array([
        number(b[k]["uniformity_U"]) for k in keys
    ])

    ok = np.isfinite(u) & np.isfinite(v)

    u, v = u[ok], v[ok]

    hb = ax.hexbin(
        u, v, gridsize=40,
        mincnt=1, bins="log",
        cmap="viridis",
        extent=(0, 1, 0, 1),
    )

    ax.plot([0, 1], [0, 1], "--", color="grey")

    ax.set(
        xlim=(0, 1.02),
        ylim=(0, 1.02),
        xlabel="Lor U",
        ylabel="Modal U",
    )

    ax.set_aspect("equal")
    mae = float(np.mean(np.abs(v-u)))

    ax.set_title(
        f"{short}\nMAE={mae:.6g}"
    )

    fig.colorbar(
        hb, ax=ax,
        shrink=0.7,
        label="Count (log scale)",
    )

    uniformity_summary.append({
        "explainer": e,
        "paired_defined": int(ok.sum()),
        "paired_undefined": int((~ok).sum()),
        "MAE": mae,
        "max_abs_difference": float(
            np.max(np.abs(v-u))
        ),
    })

save(
    fig, "p5_fig31_uniformity_density",
    "Paired per-molecule attribution uniformity across "
    "environments. Hexbin colors indicate observation "
    "density. Undefined uniformity values are excluded. "
    "Input diagnostic values are rounded to five decimals."
)

del a, b

# Figure 32: adjusted composition forest plots

a, b = paired(
    "composition_logit.csv",
    ["explainer", "covariate"],
)

covariates = [
    "n_atoms", "hetero_frac", "n_rings",
    "aromatic_frac", "n_elements",
]

cov_labels = [
    "Atom count", "Heteroatom fraction",
    "Ring count", "Aromatic fraction",
    "Distinct elements",
]

fig, axes = plt.subplots(
    2, 3, figsize=(12, 7),
    constrained_layout=True,
)

for ax, e, short in zip(axes.flat, METHODS, SHORT):

    for data, shift, label, color in [
        (a, -0.12, "Lor", BLUE),
        (b, 0.12, "Modal", ORANGE),
    ]:

        for i, cov in enumerate(covariates):
            r = data[e, cov]

            v = number(r.get("odds_ratio_per_sd"))
            lo = number(r.get("or_ci_lo"))
            hi = number(r.get("or_ci_hi"))

            if not (
                np.isfinite([v, lo, hi]).all()
                and 0 < lo <= v <= hi
            ):
                continue

            ax.errorbar(
                v, i + shift,
                xerr=[[v-lo], [hi-v]],
                fmt="o", ms=4, capsize=2,
                color=color,
                label=label if i == 0 else None,
            )

    ax.axvline(1, color="grey", ls="--")
    ax.set_xscale("log")
    ax.set_yticks(range(5), cov_labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_title(short)
    ax.set_xlabel("Adjusted odds ratio")

axes[0, 0].legend(fontsize=8)

save(
    fig, "p5_fig32_composition_forest",
    "Adjusted odds ratios for passing NE per standard "
    "deviation increase in each molecular descriptor. "
    "Intervals are based on molecule-clustered standard "
    "errors. These are exploratory associations."
)

# Figure 33: PGM structural-pattern sensitivity

a = index(
    read(LOR / "pgm_by_pattern_size.csv"),
    ["explainer", "task", "n_gt_bin"],
)

b = index(
    read(MODAL / "pgm_by_pattern_size.csv"),
    ["explainer", "task", "n_gt_bin"],
)

bins = ["1", "2-5", "6-10", "11-20", ">20"]

fig, axes = plt.subplots(
    2, 4, figsize=(12, 6),
    sharey=True, constrained_layout=True,
)

for ax, t in zip(axes.flat, TASKS):

    for data, shift, label, color in [
        (a, -0.08, "Lor", BLUE),
        (b, 0.08, "Modal", ORANGE),
    ]:
        for i, group in enumerate(bins):

            r = data.get(
                ("PGMExplainer", t, group)
            )

            if r is None:
                continue

            v = number(r["SE"])
            lo = number(r["ci_lo"])
            hi = number(r["ci_hi"])

            ax.errorbar(
                i + shift, v,
                yerr=[[max(0, v-lo)], [max(0, hi-v)]],
                color=color, fmt="o",
                ms=4, capsize=2,
            )

    ax.axhline(0.5, color="grey", ls="--")
    ax.set_xticks(range(5), bins, rotation=30)
    ax.set_ylim(0, 1.1)
    ax.set_title(t)

axes.flat[-1].axis("off")

axes.flat[-1].plot(
    [], [], "o", color=BLUE, label="Lor"
)

axes.flat[-1].plot(
    [], [], "o", color=ORANGE, label="Modal"
)

axes.flat[-1].legend(loc="center")

fig.supxlabel("Number of ground-truth pattern atoms")
fig.supylabel("PGMExplainer SE (AUROC)")

save(
    fig, "p5_fig33_pgm_pattern_sensitivity",
    "PGMExplainer SE stratified by ground-truth pattern "
    "size. Intervals reproduce the original descriptive "
    "normal-approximation intervals. Strata with fewer "
    "than 20 molecules are not reported."
)

# Figure 34: molecular numerical discrepancies

agreement = read(
    VALIDATED / "per_graph_agreement_summary.csv"
)

tolerance = delivery["summary"][
    "lor_score_rounding_tolerance"
]

discrepancies = []

fig, ax = plt.subplots(
    figsize=(9, 4.6),
    constrained_layout=True,
)

for e, short in zip(METHODS, SHORT):

    row = {"explainer": e}

    for kind in ("NE", "SE"):
        selected = [
            r for r in agreement
            if r["explainer"] == e
            and r["kind"] == kind
        ]

        n = sum(int(r["n"]) for r in selected)

        outside = sum(
            int(r["outside_lor_rounding_tolerance"])
            for r in selected
        )

        row[f"{kind}_records"] = n
        row[f"{kind}_outside_tolerance"] = outside
        row[f"{kind}_outside_percent"] = (
            100 * outside / n
        )

    discrepancies.append(row)

x = np.arange(6)

for m, shift, color in [
    ("NE", -0.18, BLUE),
    ("SE", 0.18, ORANGE),
]:
    vals = [
        r[f"{m}_outside_percent"]
        for r in discrepancies
    ]

    bars = ax.bar(
        x + shift, vals,
        width=0.35, color=color, label=m,
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.3f}%" for v in vals],
        fontsize=7,
        padding=2,
    )

ax.set_xticks(x, SHORT, rotation=30, ha="right")
ax.set_ylabel("Records outside rounding tolerance (%)")
ax.set_title("Per-molecule numerical discrepancy profile")
ax.margins(y=0.15)
ax.legend()

save(
    fig, "p5_fig34_graph_discrepancies",
    "Proportion of molecular scores outside the Lor "
    "six-decimal reporting tolerance, separated by "
    "explainer and metric. This is not an assessment "
    "of biological significance."
)

# Figure 35: molecule-cluster bootstrap intervals

a, b = paired(
    "bootstrap_task_means.csv", ["explainer"]
)

fig, axes = plt.subplots(
    1, 2, figsize=(10, 5),
    constrained_layout=True,
)

for ax, m in zip(axes, ("NE", "SE")):

    for data, shift, color, label in [
        (a, -0.12, BLUE, "Lor"),
        (b, 0.12, ORANGE, "Modal"),
    ]:

        for i, e in enumerate(METHODS):

            r = data[e,]

            v = number(r[f"{m}_mean_7tasks"])
            lo = number(r[f"{m}_ci_lo"])
            hi = number(r[f"{m}_ci_hi"])

            ax.errorbar(
                v, i + shift,
                xerr=[
                    [max(0, v-lo)],
                    [max(0, hi-v)],
                ],
                color=color,
                fmt="o", ms=5, capsize=3,
                label=label if i == 0 else None,
            )

    ax.set_xlim(0, 1.03)
    ax.set_yticks(range(6), SHORT)
    ax.invert_yaxis()
    ax.set_xlabel(f"Mean {m} across seven tasks")
    ax.set_title(f"{m}: molecule-cluster bootstrap")
    ax.legend(fontsize=8)

save(
    fig, "p5_fig35_bootstrap_comparison",
    "Seven-task mean estimates with percentile intervals "
    "from 2,000 molecule-cluster bootstrap resamples. "
    "Overlapping intervals do not establish statistical "
    "equivalence between environments."
)

# Persist supporting numerical summaries.

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

write_csv(
    OUT / "uniformity_agreement.csv",
    uniformity_summary,
)

write_csv(
    OUT / "method_discrepancies.csv",
    discrepancies,
)

outside_total = sum(
    r[f"{m}_outside_tolerance"]
    for r in discrepancies
    for m in ("NE", "SE")
)

assert outside_total == delivery["summary"][
    "per_graph_records_outside_tolerance"
]

lines = [
    "# Phase 5F-D: Comparative Robustness Figures",
    "",
    "Molecular AI Dynamics and Attribution Uniformity Evaluation",
    "",
]

for name, caption in CAP.items():
    lines += [
        f"## {name}",
        "",
        f"![{name}]({name}.png)",
        "",
        caption,
        "",
        f"[SVG]({name}.svg) | [PDF]({name}.pdf)",
        "",
    ]

(OUT / "CAPTIONS.md").write_text(
    "\n".join(lines), encoding="utf-8"
)

manifest = {
    "phase": "5F-D",
    "figure_count": len(CAP),
    "figure_exports": len(CAP) * 3,
    "png_dpi": 300,
    "validated_source": VALIDATED.name,
    "rounding_tolerance": tolerance,
    "per_graph_discrepancies": outside_total,
    "new_cloud_compute": False,
    "sha256": {
        p.name: hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in sorted(OUT.iterdir())
        if p.is_file()
        and p.name != "figure_manifest.json"
    },
}

(OUT / "figure_manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8",
)

print("\nMETHOD-SPECIFIC DISCREPANCIES")

for row in discrepancies:
    print(row)

print("\nUNIFORMITY AGREEMENT")

for row in uniformity_summary:
    print(row)

print(json.dumps(manifest, indent=2))
print("PHASE 5F-D COMPLETE")