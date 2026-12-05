import csv
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

P5 = ROOT / "modal_app/results"
E = P5 / "phase5e"
F = P5 / "phase5f"

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

aggregate = read_json(E / "validation_summary.json")
delivery = read_json(F / "latest_delivery.json")
validation = delivery["summary"]

V = F / ("validated_" + delivery["archive_sha256"][:12])
C = F / "comparative_figures"

outliers = read_json(F / "pgm_uniformity_outliers.json")

assert aggregate["matched_combinations"] == 42
assert validation["artifact_checksums_verified"] == 84
assert validation["per_graph_records"] == 210000
assert validation["modal_evaluator_validation_passed"]

# Verify downloaded research artifacts.
manifest = read_json(V / "SHA256SUMS.json")

for name, expected in manifest.items():
    assert sha(V / name) == expected, name

comparative_manifest = read_json(
    C / "figure_manifest.json"
)

for name, expected in comparative_manifest["sha256"].items():
    assert sha(C / name) == expected, name

methods = read_csv(C / "method_discrepancies.csv")
uniformity = read_csv(C / "uniformity_agreement.csv")

total = validation["per_graph_records"]
outside = validation["per_graph_records_outside_tolerance"]
agreement = 100 * (total-outside) / total

deconv = next(
    r for r in methods
    if r["explainer"] == "Deconvolution"
)

deconv_count = (
    int(deconv["NE_outside_tolerance"])
    + int(deconv["SE_outside_tolerance"])
)

matches = sum(
    aggregate["overall"][m]["matching_at_4dp"]
    for m in ("NE", "SE")
)

reports = ROOT / "reports"
reports.mkdir(exist_ok=True)

lines = [
    "# Cross-Environment Reproducibility and Robustness",
    "",
    "## Molecular AI Dynamics and Attribution Uniformity Evaluation",
    "",
    "Research milestone: Phase 5",
    "",
    "## Executive summary",
    "",
    "We reproduced six explanation methods across seven molecular "
    "prediction tasks using pretrained GIN checkpoints and the "
    "same 5,000-molecule test split in Lor and Modal.",
    "",
    "The principal experimental matrices contain 420,000 "
    "explanation evaluations in total, with an additional "
    "10,000 targeted repeat evaluations for artifact recovery.",
    "",
    "These evaluations do not represent independent unique "
    "molecules or independently trained models.",
    "",
    "## Cross-environment aggregate comparison",
    "",
    "| Metric | NE | SE |",
    "|---|---:|---:|",
]

for label, field in [
    ("Lor mean", "lor_mean"),
    ("Modal mean", "modal_mean"),
    ("Mean absolute error", "MAE"),
    ("RMSE", "RMSE"),
    ("Maximum absolute difference", "max_absolute_difference"),
]:
    lines.append(
        f"| {label} | "
        f"{aggregate['overall']['NE'][field]:.8f} | "
        f"{aggregate['overall']['SE'][field]:.8f} |"
    )

lines += [
    "",
    f"Four-decimal aggregate agreement: {matches}/84.",
    "",
    "## Per-molecule validation",
    "",
    f"- Experimental artifact checksums verified: "
    f"{validation['artifact_checksums_verified']}/84.",
    f"- Compared records: {total:,}.",
    f"- Within six-decimal reporting tolerance: "
    f"{total-outside:,} ({agreement:.4f}%).",
    f"- Outside tolerance: {outside:,}.",
    f"- Metadata mismatches: "
    f"{validation['cross_environment_metadata_mismatches']}.",
    f"- Prediction mismatches: "
    f"{validation['cross_environment_prediction_mismatches']}.",
    f"- Weighted F1 checks: "
    f"{validation['weighted_F1_cells_checked']}.",
    f"- Maximum cross-environment F1 difference: "
    f"{validation['max_cross_environment_f1_difference']}.",
    "",
    "Weighted F1 was independently recomputed from stored "
    "predictions; no fresh checkpoint inference was performed.",
    "",
    "## Independent evaluator verification",
    "",
    f"- NE records: {validation['NE_records']:,}.",
    f"- NE mismatches: "
    f"{validation['modal_evaluator_validation']['ne_mismatch']}.",
    f"- SE records: {validation['SE_records']:,}.",
    f"- Maximum SE evaluator error: "
    f"{validation['modal_evaluator_validation']['se_max_abs_diff']:.10g}.",
    "",
    "## Method-specific numerical discrepancies",
    "",
    "| Explainer | NE outside tolerance | SE outside tolerance |",
    "|---|---:|---:|",
]

for r in methods:
    lines.append(
        f"| {r['explainer']} | "
        f"{r['NE_outside_tolerance']} | "
        f"{r['SE_outside_tolerance']} |"
    )

lines += [
    "",
    f"Deconvolution accounts for {deconv_count:,} of "
    f"{outside:,} discrepancies "
    f"({100*deconv_count/outside:.2f}%).",
    "",
    "The causal mechanism of this method-specific numerical "
    "sensitivity has not been established.",
    "",
    "## Attribution uniformity",
    "",
    "The diagnostic is defined as U = exp(H(p))/n, where "
    "p is the normalized absolute atom attribution vector.",
    "",
    "This is an effective-fraction uniformity measure, not "
    "a novel entropy formula or a direct faithfulness metric.",
    "",
    "| Explainer | Paired records | MAE | Maximum difference |",
    "|---|---:|---:|---:|",
]

for r in uniformity:
    lines.append(
        f"| {r['explainer']} | {r['paired_defined']} | "
        f"{float(r['MAE']):.8g} | "
        f"{float(r['max_abs_difference']):.8g} |"
    )

robust = validation["robustness_summary"]
shuffle = robust["shuffle_NE_invariance"]
rho = robust["uniformity_vs_NE_cell_level"]
gradient = robust["uniformity_vs_NE_cell_level_gradient_only"]

lines += [
    "",
    "## Robustness observations",
    "",
    f"- Shuffled NE records checked: {shuffle['checked']:,}.",
    f"- NE scores changed by shuffling: {shuffle['changed']}.",
    f"- All-explainer Spearman rho: {rho['spearman_rho']:.6f}.",
    f"- Gradient-only Spearman rho: "
    f"{gradient['spearman_rho']:.6f}.",
    "- Correlations are exploratory because cells share "
    "tasks, molecules and methods.",
    "",
    "The synthetic controls and permutation invariance "
    "demonstrate limitations of interpreting NE alone as "
    "evidence of explanation faithfulness.",
    "",
    "## PGMExplainer uniformity differences",
    "",
    f"Records differing at exported uniformity precision: "
    f"{outliers['uniformity_differences']}.",
    "",
    "See the machine-readable outlier report under "
    "modal_app/results/phase5f/pgm_uniformity_outliers.json.",
    "",
    "## Limitations",
    "",
    "- Six of the original paper's explanation methods were tested.",
    "- One pretrained checkpoint per task and one test split.",
    "- No independent model retraining or new biological dataset.",
    "- Lor per-graph scores were exported to six decimal places.",
    "- Uniformity diagnostics were exported to five decimal places.",
    "- Exact cross-environment tensor identity is not established.",
    "- Available Lor metadata does not contain full graph fingerprints.",
    "- Descriptive agreement is not formal statistical equivalence.",
    "- The Deconvolution discrepancy mechanism remains unresolved.",
    "- Molecular composition associations are not causal effects.",
    "- The findings do not establish clinical utility.",
    "",
    "## Scientific verdict",
    "",
    "Strong numerical reproducibility of the selected experimental "
    "matrix, with method-specific deviations and replicated "
    "limitations of the null-explanation criterion.",
    "",
    "The central tested PGMExplainer comparison is supported "
    "under the reproduced configuration. Broader reproduction "
    "of the original paper remains partial.",
    "",
    "## Research provenance",
    "",
    "Original paper: arXiv:2505.22252v2.",
    "",
    "See the repository's original source manifests, "
    "THIRD_PARTY.md, CITATION.cff and AI_USAGE.md.",
    "",
    "This report is an unpublished research artifact. "
    "It has not been peer reviewed.",
]

report = reports / "CROSS_ENVIRONMENT_VALIDATION.md"

report.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

# Build a comprehensive figure gallery.
groups = [
    ("Original reproduction", ROOT / "figures", 8),
    ("Lor robustness study",
     ROOT / "experiments/robustness/figures", 7),
    ("Cross-environment aggregate validation", E / "figures", 6),
    ("Modal robustness replication", V / "figures", 7),
    ("Comparative robustness validation", C, 7),
]

gallery = [
    "# Scientific Figure Gallery",
    "",
    "All figures are generated from experimental data.",
    "",
]

figure_count = 0
export_count = 0

for title, folder, expected in groups:
    pngs = sorted(folder.glob("*.png"))
    assert len(pngs) == expected, (folder, len(pngs))

    gallery += [f"## {title}", ""]

    for p in pngs:
        for ext in (".png", ".svg", ".pdf"):
            q = p.with_suffix(ext)
            assert q.is_file() and q.stat().st_size > 0, q
            export_count += 1

        relative = p.relative_to(ROOT).as_posix()

        gallery += [
            f"### {p.stem}",
            "",
            f"![{p.stem}]({relative})",
            "",
            f"[SVG]({relative[:-4]}.svg) | "
            f"[PDF]({relative[:-4]}.pdf)",
            "",
        ]

        figure_count += 1

    captions = folder / "CAPTIONS.md"

    if captions.exists():
        gallery += [
            f"[Scientific captions]"
            f"({captions.relative_to(ROOT).as_posix()})",
            "",
        ]

assert figure_count == 35
assert export_count == 105

(ROOT / "FIGURE_GALLERY.md").write_text(
    "\n".join(gallery),
    encoding="utf-8"
)

# Update README without replacing existing content.
readme = ROOT / "README.md"
text = readme.read_text(encoding="utf-8-sig")

begin = "<!-- PHASE5_RESEARCH_START -->"
end = "<!-- PHASE5_RESEARCH_END -->"

section = f""" 
{begin}

## Independent cross-environment validation

| Research metric | Result |
|---|---:|
| Molecular test positions | 5,000 |
| Prediction tasks | 7 |
| Explanation methods | 6 |
| Principal explanation evaluations | 420,000 |
| Targeted repeat evaluations | 10,000 |
| Verified persistent artifacts | 84/84 |
| Per-molecule reporting agreement | {agreement:.2f}% |
| Scientific figures | {figure_count} |
| Figure exports | {export_count} |

![Cross-environment agreement](modal_app/results/phase5e/figures/p5_fig16_parity.png)

![Uniformity comparison](modal_app/results/phase5f/comparative_figures/p5_fig31_uniformity_density.png)

![Numerical discrepancy profile](modal_app/results/phase5f/comparative_figures/p5_fig34_graph_discrepancies.png)

- [Complete scientific figure gallery](FIGURE_GALLERY.md)
- [Cross-environment scientific report](reports/CROSS_ENVIRONMENT_VALIDATION.md)
- [Aggregate validation results](modal_app/results/phase5e/)
- [Independent robustness replication](modal_app/results/phase5f/)

Research status: experimental investigation completed;
manuscript and interactive application development pending.
Not peer reviewed.

{end}
"""

if begin in text:
    assert end in text
    start = text.index(begin)
    stop = text.index(end, start) + len(end)
    text = text[:start] + section.strip() + text[stop:]
else:
    text += "\n\n" + section.strip() + "\n"

readme.write_text(text, encoding="utf-8")

print("Research report:", report)
print("Verified scientific figures:", figure_count)
print("Verified figure exports:", export_count)
print("Downloaded artifact checksums:", len(manifest))
print("Comparative manifest entries:",
      len(comparative_manifest["sha256"]))
print("README and figure gallery updated.")
print("PHASE 5G DOCUMENTATION COMPLETE")