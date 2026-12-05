import csv
import gzip
import json
from pathlib import Path

root = Path.cwd()
base = root / "modal_app/results/phase5f"

delivery = json.loads(
    (base / "latest_delivery.json").read_text()
)

validated = base / (
    "validated_" + delivery["archive_sha256"][:12]
)

lor = root / "experiments/robustness/results"
modal = validated / "robustness_results"

def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = {}
        for r in csv.DictReader(f):
            if r["explainer"] == "PGMExplainer":
                key = (r["task"], int(r["test_position"]))
                assert key not in rows
                rows[key] = r
        return rows

a = load(lor / "per_graph_diagnostics.csv.gz")
b = load(modal / "per_graph_diagnostics.csv.gz")

assert set(a) == set(b)
assert len(a) == 35000

differences = []

for key in a:
    u = float(a[key]["uniformity_U"])
    v = float(b[key]["uniformity_U"])

    if abs(u-v) > 1e-8:
        differences.append({
            "task": key[0],
            "test_position": key[1],
            "n_atoms": a[key]["n_atoms"],
            "n_gt_atoms": a[key]["n_gt_atoms"],
            "kind": a[key]["kind"],
            "lor_score": float(a[key]["score"]),
            "modal_score": float(b[key]["score"]),
            "lor_U": u,
            "modal_U": v,
            "absolute_difference": abs(v-u),
        })

differences.sort(
    key=lambda r: r["absolute_difference"],
    reverse=True
)

report = {
    "paired_records": len(a),
    "uniformity_differences": len(differences),
    "uniformity_reporting_precision": 5,
    "differences": differences,
    "mechanism_established": False,
}

out = base / "pgm_uniformity_outliers.json"

out.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))