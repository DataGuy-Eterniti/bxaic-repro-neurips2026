"""Phase 5E: Cross-environment aggregate scientific validation."""

import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from decimal import Decimal, ROUND_HALF_EVEN

ROOT = Path(__file__).resolve().parents[1]

DEST = ROOT / "modal_app/results/phase5e"
DEST.mkdir(parents=True, exist_ok=True)

TASKS = [
    "B", "P", "X", "indole",
    "PAINS", "rings-count", "rings-max",
]

METHODS = [
    "Saliency",
    "Deconvolution",
    "InputXGradient",
    "GuidedBackprop",
    "IntegratedGradients",
    "PGMExplainer",
]

EXPECTED = {
    (task, method)
    for task in TASKS
    for method in METHODS
}

SMOKE = {
    ("PAINS", "Saliency"),
    ("PAINS", "PGMExplainer"),
}

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def normalize(value):
    return re.sub(
        r"[^a-z0-9]", "",
        str(value).lower()
    )

def canonical(value, allowed):
    aliases = {
        "pgmexp": "PGMExplainer",
        "pgm": "PGMExplainer",
    }

    value = aliases.get(normalize(value), value)

    matches = [
        item for item in allowed
        if normalize(item) == normalize(value)
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Unrecognized value: {value}"
        )

    return matches[0]

def find_column(fields, candidates):
    for candidate in candidates:
        matches = [
            field for field in fields
            if normalize(field) == normalize(candidate)
        ]
        if len(matches) == 1:
            return matches[0]

    raise ValueError(
        f"Required column unavailable. "
        f"Expected one of {candidates}. "
        f"Available columns: {fields}"
    )

def metric(value):
    number = float(value)

    if not math.isfinite(number):
        raise ValueError("Nonfinite metric")

    if not 0 <= number <= 1:
        raise ValueError(
            f"Metric outside [0,1]: {number}"
        )

    return number

def round4(value):
    return Decimal(str(value)).quantize(
        Decimal("0.0001"),
        rounding=ROUND_HALF_EVEN,
    )

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# Validate the completed Phase 5D batch.
execution_path = (
    ROOT / "modal_app/results/phase5d/execution_all.json"
)

execution = read_json(execution_path)

if (
    execution["scheduled"] != 40
    or execution["completed"] != 40
    or execution["failed"] != 0
):
    raise RuntimeError(
        "The Phase 5D matrix is incomplete."
    )

# Load original Lor results.
lor_path = ROOT / "results/results.csv"

with lor_path.open(
    encoding="utf-8-sig", newline=""
) as handle:

    reader = csv.DictReader(handle)
    fields = reader.fieldnames

    print("Lor CSV columns:", fields)

    task_col = find_column(
        fields, ["task", "dataset"]
    )

    method_col = find_column(
        fields, ["explainer", "method"]
    )

    ne_col = find_column(
        fields,
        [
            "NE", "NE_mean", "mean_NE",
            "NE_reproduced", "reproduced_NE",
            "NE_repro", "repro_NE",
        ],
    )

    se_col = find_column(
        fields,
        [
            "SE", "SE_mean", "mean_SE",
            "SE_reproduced", "reproduced_SE",
            "SE_repro", "repro_SE",
        ],
    )

    print("Selected Lor NE column:", ne_col)
    print("Selected Lor SE column:", se_col)

    lor = {}

    for row in reader:
        key = (
            canonical(row[task_col], TASKS),
            canonical(row[method_col], METHODS),
        )

        if key in lor:
            raise ValueError(
                f"Duplicate Lor combination: {key}"
            )

        lor[key] = {
            "NE": metric(row[ne_col]),
            "SE": metric(row[se_col]),
        }

# Load the 40 remaining Modal combinations.
modal_path = (
    ROOT / "modal_app/results/phase5d/summary_all.json"
)

modal_rows = read_json(modal_path)
modal = {}

for row in modal_rows:
    key = (
        canonical(row["task"], TASKS),
        canonical(row["explainer"], METHODS),
    )

    if key in modal:
        raise ValueError(
            f"Duplicate Modal combination: {key}"
        )

    if row["status"] != "COMPLETE":
        raise RuntimeError(
            f"Unsuccessful experiment: {key}"
        )

    if row["n_explanations"] != 5000:
        raise RuntimeError(
            f"Incorrect explanation count: {key}"
        )

    modal[key] = {
        "NE": metric(row["NE"]),
        "SE": metric(row["SE"]),
        "n_explanations": 5000,
        "source": "phase5d",
        "runtime_seconds": row["runtime_seconds"],
    }

if set(modal) != EXPECTED - SMOKE:
    raise RuntimeError(
        "Phase 5D combination coverage mismatch."
    )

# Recover both preliminary PAINS runs from actual logs.
smoke_paths = [
    (
        "Saliency",
        "phase5b_pains_saliency",
    ),
    (
        "PGMExplainer",
        "phase5c_pains_pgm",
    ),
]

sources = [
    lor_path,
    modal_path,
    execution_path,
]

for method, folder in smoke_paths:
    directory = ROOT / "modal_app/results" / folder

    report_path = directory / "report.json"

    log_path = (
        directory / f"evaluate_PAINS_{method}.log"
    )

    report = read_json(report_path)

    if report["status"] != "EXECUTION_COMPLETE":
        raise RuntimeError(
            f"Smoke execution failed: {method}"
        )

    if not report["upstream_checksums_verified"]:
        raise RuntimeError(
            "Upstream verification missing."
        )

    log = log_path.read_text(
        encoding="utf-8-sig",
        errors="replace",
    )

    ne = re.findall(
        r"(?m)^Empty:\s*[\d.]+\s*\|\s*Avg:\s*([\d.]+)",
        log,
    )

    se = re.findall(
        r"(?m)^Non empty:\s*[\d.]+\s*\|\s*Avg:\s*([\d.]+)",
        log,
    )

    if len(ne) != 1 or len(se) != 1:
        raise RuntimeError(
            f"Unexpected metric records: {method}"
        )

    modal[("PAINS", method)] = {
        "NE": metric(ne[0]),
        "SE": metric(se[0]),
        "n_explanations": 5000,
        "source": folder,
        "runtime_seconds": report["runtime_seconds"],
    }

    sources.extend([report_path, log_path])

# Strict matrix alignment.
if set(lor) != EXPECTED:
    raise RuntimeError(
        f"Lor matrix mismatch. "
        f"Missing={EXPECTED-set(lor)} "
        f"Unexpected={set(lor)-EXPECTED}"
    )

if set(modal) != EXPECTED:
    raise RuntimeError(
        f"Modal matrix mismatch. "
        f"Missing={EXPECTED-set(modal)}"
    )

comparison = []

for task in TASKS:
    for method in METHODS:
        key = (task, method)

        row = {
            "task": task,
            "explainer": method,
            "n_explanations": 5000,
            "modal_source": modal[key]["source"],
        }

        for name in ("NE", "SE"):
            a = lor[key][name]
            b = modal[key][name]

            row[f"lor_{name}"] = a
            row[f"modal_{name}"] = b

            row[f"delta_{name}"] = b - a
            row[f"abs_delta_{name}"] = abs(b - a)

            row[f"match_4dp_{name}"] = (
                round4(a) == round4(b)
            )

        comparison.append(row)

def summarize(rows, name):
    differences = [
        row[f"delta_{name}"]
        for row in rows
    ]

    errors = [abs(x) for x in differences]

    matches = sum(
        row[f"match_4dp_{name}"]
        for row in rows
    )

    return {
        "n_combinations": len(rows),
        "lor_mean": statistics.mean(
            row[f"lor_{name}"] for row in rows
        ),
        "modal_mean": statistics.mean(
            row[f"modal_{name}"] for row in rows
        ),
        "mean_signed_difference": (
            statistics.mean(differences)
        ),
        "MAE": statistics.mean(errors),
        "RMSE": math.sqrt(
            statistics.mean(x*x for x in differences)
        ),
        "max_absolute_difference": max(errors),
        "matching_at_4dp": matches,
        "match_fraction": matches / len(rows),
        "largest_discrepancy": {
            "task": rows[errors.index(max(errors))]["task"],
            "explainer": rows[errors.index(max(errors))]["explainer"],
        },
    }

overall = {
    name: summarize(comparison, name)
    for name in ("NE", "SE")
}

by_method = []

for method in METHODS:
    subset = [
        row for row in comparison
        if row["explainer"] == method
    ]

    for name in ("NE", "SE"):
        by_method.append({
            "explainer": method,
            "metric": name,
            **summarize(subset, name),
        })

all_match = all(
    row["match_4dp_NE"] and row["match_4dp_SE"]
    for row in comparison
)

report = {
    "phase": "5E",
    "status": "COMPARISON_COMPLETE",
    "matched_combinations": len(comparison),
    "lor_explanation_evaluations": 210000,
    "modal_explanation_evaluations": 210000,
    "comparison_level": "aggregate_scores",
    "modal_reporting_precision": "4_decimal_places",
    "all_metrics_match_at_4dp": all_match,
    "full_precision_parity_verified": False,
    "per_graph_parity_verified": False,
    "weighted_F1_verified": False,
    "overall": overall,
    "by_explainer": by_method,
    "input_sha256": {
        str(path.relative_to(ROOT)): sha256(path)
        for path in sources
    },
}

def write_csv(path, rows):
    with path.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)

write_csv(
    DEST / "cross_environment_comparison.csv",
    comparison,
)

write_csv(
    DEST / "per_explainer_summary.csv",
    by_method,
)

(DEST / "validation_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print(json.dumps({
    "matched_combinations": len(comparison),
    "all_metrics_match_at_4dp": all_match,
    "overall": overall,
}, indent=2))

print("\nPER-EXPLAINER COMPARISON")

for row in by_method:
    print(
        f"{row['explainer']:22s} "
        f"{row['metric']} "
        f"Lor={row['lor_mean']:.6f} "
        f"Modal={row['modal_mean']:.6f} "
        f"MAE={row['MAE']:.8f} "
        f"Matches={row['matching_at_4dp']}/7"
    )

print(f"\nReports saved to: {DEST}")