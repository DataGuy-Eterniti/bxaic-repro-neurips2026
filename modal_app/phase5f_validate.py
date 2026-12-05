"""Phase 5F: independent Modal robustness validation."""

import json
import hashlib
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]

app = modal.App("bxaic-phase5f-robustness")

volume = modal.Volume.from_name(
    "bxaic-phase5d-artifacts",
    create_if_missing=False,
)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "curl", "ca-certificates")
    .run_commands(
        "python -m pip install numpy==1.26.0",
        "python -m pip install torch==2.2.2+cpu "
        "--index-url https://download.pytorch.org/whl/cpu",
        "python -m pip install "
        "torch-geometric==2.5.3 "
        "captum==0.7.0 "
        "rdkit==2022.9.5 "
        "networkx==3.1 "
        "scikit-learn==1.7.2 "
        "scipy==1.15.3 "
        "pandas==2.3.3 "
        "tqdm==4.70.1"
    )
    .run_commands(
        "python -m pip install "
        "pgmpy==0.1.26 "
        "statsmodels==0.15.0 "
        "matplotlib==3.10.9 "
        "psutil==7.2.2 "
        "numpy==1.26.0"
    )
    .add_local_dir(
        ROOT / "scripts",
        "/research_input/scripts",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        ROOT / "patches",
        "/research_input/patches",
    )
    .add_local_file(
        ROOT / "manifests/upstream_inputs.sha256",
        "/research_input/manifests/upstream_inputs.sha256",
    )
)


TASKS = [
    "B", "P", "X", "indole",
    "PAINS", "rings-count", "rings-max",
]

GRADIENTS = [
    "Saliency",
    "Deconvolution",
    "InputXGradient",
    "GuidedBackprop",
    "IntegratedGradients",
]

COMPLETED_SMOKE_TESTS = {
    ("PAINS", "Saliency"),
    ("PAINS", "PGMExplainer"),
}

CACHE = Path("/artifacts/upstream-cache")
RUNS = Path("/artifacts/experiments")

MOUNT = {"/artifacts": volume}


def execute(command, cwd, env, log_path, timeout):
    import subprocess

    print(f"Executing: {' '.join(map(str, command))}", flush=True)

    # PHASE5D_VOLUME_FIX_V1
    # Never give subprocesses a persistent Volume file handle.
    import os
    import signal
    import tempfile

    fd, temporary_name = tempfile.mkstemp(
        prefix="bxaic-log-",
        suffix=".log",
        dir="/tmp",
    )

    os.close(fd)
    temporary_log = Path(temporary_name)
    process = None

    try:
        with temporary_log.open(
            "w", encoding="utf-8"
        ) as handle:

            process = subprocess.Popen(
                command,
                cwd=str(cwd),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            try:
                process.wait(timeout=timeout)

            except BaseException:
                try:
                    os.killpg(
                        process.pid,
                        signal.SIGKILL,
                    )
                except ProcessLookupError:
                    pass

                process.wait()
                raise

            result = process

    finally:
        try:
            log_path.write_bytes(
                temporary_log.read_bytes()
            )
        finally:
            temporary_log.unlink(missing_ok=True)

    content = log_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    print(content[-2000:], flush=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {result.returncode}; "
            f"log={log_path.name}"
        )

    return content


def checksum(path):
    import hashlib

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()



image = (
    image
    .add_local_dir(
        ROOT / "experiments/robustness/scripts",
        "/validation_input/robustness_scripts",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_file(
        ROOT / "results/per_graph_scores.csv.gz",
        "/validation_input/lor_per_graph.csv.gz",
    )
    .add_local_file(
        ROOT / "results/results.csv",
        "/validation_input/lor_results.csv",
    )
    .add_local_file(
        ROOT / "modal_app/results/phase5d/summary_all.json",
        "/validation_input/phase5d.json",
    )
    .add_local_file(
        ROOT / "modal_app/results/phase5f/recovery/recovery_summary.json",
        "/validation_input/recovery.json",
    )
)

TASKS = [
    "B", "P", "X", "indole",
    "PAINS", "rings-count", "rings-max",
]

METHODS = [
    "Saliency", "Deconvolution",
    "InputXGradient", "GuidedBackprop",
    "IntegratedGradients", "PGMExplainer",
]

EXPECTED = {
    (t, e) for t in TASKS for e in METHODS
}

MOUNT = Path("/artifacts")
INPUT = Path("/validation_input")


def digest(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


@app.function(
    image=image,
    volumes={"/artifacts": volume},
    cpu=2,
    memory=8192,
    timeout=3600,
    retries=0,
    max_containers=1,
)
def validate_robustness():
    import csv
    import gzip
    import math
    import os
    import shutil
    import statistics
    import subprocess
    import sys
    import tempfile
    import time
    import zipfile
    from decimal import Decimal

    import numpy as np
    import torch
    from sklearn.metrics import f1_score

    started = time.perf_counter()

    torch.set_num_threads(1)

    volume.reload()

    # Use trusted artifacts generated by our own jobs.
    reports = json.loads(
        (INPUT / "phase5d.json").read_text()
    )

    recovery = json.loads(
        (INPUT / "recovery.json").read_text()
    )

    assert recovery["status"] == "RECOVERY_COMPLETE"

    reports += recovery["results"]

    records = {}

    for r in reports:
        key = (r["task"], r["explainer"])

        assert key not in records, key
        assert r["status"] == "COMPLETE", key
        assert r["n_explanations"] == 5000, key

        records[key] = r

    assert set(records) == EXPECTED

    cached = MOUNT / "upstream-cache/external/B-XAIC"
    runs = MOUNT / "experiments"

    subprocess.run(
        [
            "sha256sum", "-c",
            "/research_input/manifests/upstream_inputs.sha256",
        ],
        cwd=str(cached),
        check=True,
    )

    sys.path.insert(0, str(cached))

    with tempfile.TemporaryDirectory(
        prefix="bxaic-phase5f-"
    ) as tmp:

        work = Path(tmp)

        upstream = work / "upstream"
        phase3 = work / "modal_reference"
        robustness = work / "robustness"

        results = robustness / "results"
        logs = work / "logs"

        for path in [
            upstream,
            upstream / "out",
            phase3 / "results",
            results,
            robustness / "cache",
            robustness / "figures",
            logs,
        ]:
            path.mkdir(parents=True, exist_ok=True)

        (upstream / "data").symlink_to(
            cached / "data",
            target_is_directory=True,
        )

        shutil.copytree(
            INPUT / "robustness_scripts",
            robustness / "scripts",
        )

        # Check every mask and score against the
        # independently recorded experiment checksums.
        integrity = []

        for task, method in sorted(EXPECTED):
            tag = f"{task}_{method}"
            directory = runs / tag
            r = records[task, method]

            for suffix, field in [
                (".pt", "mask_sha256"),
                ("_res.pt", "score_sha256"),
            ]:

                path = directory / f"{tag}{suffix}"

                if not path.is_file():
                    raise FileNotFoundError(path)

                actual = digest(path)

                if actual != r[field]:
                    raise RuntimeError(
                        f"Checksum mismatch: {path}"
                    )

                (upstream / "out" / path.name).symlink_to(path)

                integrity.append({
                    "task": task,
                    "explainer": method,
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": actual,
                    "verified": True,
                })

        assert len(integrity) == 84

        print(
            "All 84 artifact checksums verified.",
            flush=True,
        )

        with (INPUT / "lor_results.csv").open(
            newline=""
        ) as f:

            lor_cells = {
                (r["task"], r["explainer"]): r
                for r in csv.DictReader(f)
            }

        assert set(lor_cells) == EXPECTED

        # Reconstruct scores from Modal evaluation
        # artifacts rather than reusing Lor scores.
        fields = [
            "task", "explainer", "test_position",
            "y", "pred", "n_nodes", "n_gt_nodes",
            "kind", "score",
        ]

        score_file = (
            phase3 / "results/per_graph_scores.csv.gz"
        )

        cells = []
        reference = {}
        graph_identity = {}
        counts = {"NE": 0, "SE": 0}
        total = 0

        def fingerprint(tensor):
            x = tensor.detach().cpu().contiguous()

            h = hashlib.sha256()
            h.update(str(x.dtype).encode())
            h.update(str(tuple(x.shape)).encode())
            h.update(x.numpy().tobytes())

            return h.hexdigest()

        with gzip.open(
            score_file, "wt", newline=""
        ) as f:

            writer = csv.DictWriter(
                f, fieldnames=fields
            )
            writer.writeheader()

            for task in TASKS:
                for method in METHODS:
                    tag = f"{task}_{method}"

                    res = torch.load(
                        upstream / "out" / f"{tag}_res.pt",
                        map_location="cpu",
                        weights_only=False,
                    )

                    ex = torch.load(
                        upstream / "out" / f"{tag}.pt",
                        map_location="cpu",
                        weights_only=False,
                    )["explanations"]

                    assert len(ex) == 5000, tag

                    metrics = res["metrics"]

                    ne = metrics["empty_ex"].double()
                    se = metrics["non_empty_ex"].double()

                    assert torch.isfinite(ne).all()
                    assert torch.isfinite(se).all()
                    assert len(ne) + len(se) == 5000

                    y = [
                        int(e.y.flatten()[0])
                        for e in ex
                    ]

                    pred = [
                        int(e.pred.flatten().argmax())
                        for e in ex
                    ]

                    recomputed_f1 = float(
                        f1_score(
                            y, pred,
                            average="weighted",
                        )
                    )

                    stored_f1 = float(metrics["f1"])

                    i_ne = 0
                    i_se = 0

                    for pos, e in enumerate(ex):

                        gt = e.gt_node_mask.detach().cpu()

                        assert gt.numel() == e.x.shape[0]

                        graph_key = (
                            fingerprint(e.x),
                            fingerprint(e.edge_index),
                        )

                        if pos not in graph_identity:
                            graph_identity[pos] = graph_key

                        assert (
                            graph_identity[pos] == graph_key
                        ), ("Graph alignment", tag, pos)

                        task_key = (
                            y[pos],
                            pred[pos],
                            fingerprint(gt),
                        )

                        ref_key = (task, pos)

                        if ref_key not in reference:
                            reference[ref_key] = task_key

                        assert (
                            reference[ref_key] == task_key
                        ), ("Task alignment", tag, pos)

                        if gt.min() == gt.max():
                            kind = "NE"
                            score = float(ne[i_ne])
                            i_ne += 1
                            assert score in (0.0, 1.0)
                        else:
                            kind = "SE"
                            score = float(se[i_se])
                            i_se += 1
                            assert 0 <= score <= 1

                        writer.writerow({
                            "task": task,
                            "explainer": method,
                            "test_position": pos,
                            "y": y[pos],
                            "pred": pred[pos],
                            "n_nodes": int(e.x.shape[0]),
                            "n_gt_nodes": int(gt.sum()),
                            "kind": kind,
                            "score": repr(score),
                        })

                        counts[kind] += 1
                        total += 1

                    assert i_ne == len(ne)
                    assert i_se == len(se)

                    lor = lor_cells[task, method]

                    row = {
                        "task": task,
                        "explainer": method,
                        "n_graphs": len(ex),
                        "n_NE": len(ne),
                        "n_SE": len(se),
                        "NE": float(ne.mean()),
                        "SE": float(se.mean()),
                        "f1_stored": stored_f1,
                        "f1_recomputed": recomputed_f1,
                        "f1_internal_abs_delta": abs(
                            stored_f1-recomputed_f1
                        ),
                        "lor_f1_recomputed": float(
                            lor["f1_recomputed"]
                        ),
                        "f1_cross_environment_abs_delta": abs(
                            recomputed_f1
                            - float(lor["f1_recomputed"])
                        ),
                    }

                    for m in ("NE", "SE"):
                        row[f"lor_{m}"] = float(lor[m])
                        row[f"delta_{m}"] = (
                            row[m] - float(lor[m])
                        )

                    cells.append(row)

                    print(
                        tag,
                        f"NE={row['NE']:.8f}",
                        f"SE={row['SE']:.8f}",
                        f"F1={recomputed_f1:.8f}",
                        flush=True,
                    )

                    del ex, res, metrics, ne, se

        assert total == 210000
        assert counts == {"NE": 136428, "SE": 73572}
        assert len(graph_identity) == 5000
        assert len(reference) == 35000

        def write_csv(path, rows):
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(rows[0])
                )
                writer.writeheader()
                writer.writerows(rows)

        write_csv(
            work / "artifact_integrity.csv",
            integrity,
        )

        write_csv(
            work / "full_precision_cell_comparison.csv",
            cells,
        )

        # Compare corresponding molecular records.
        # Lor scores were exported at six decimals.
        with gzip.open(
            INPUT / "lor_per_graph.csv.gz", "rt"
        ) as f:

            lor_graphs = {}

            for r in csv.DictReader(f):
                key = (
                    r["task"], r["explainer"],
                    int(r["test_position"]),
                )

                assert key not in lor_graphs
                lor_graphs[key] = r

        assert len(lor_graphs) == 210000

        comparison = {
            (t, e, m): {
                "n": 0,
                "sum_absolute_error": 0.0,
                "max_absolute_error": 0.0,
                "outside_lor_rounding_tolerance": 0,
            }
            for t in TASKS for e in METHODS
            for m in ("NE", "SE")
        }

        metadata_mismatches = 0
        prediction_mismatches = 0
        seen = set()

        tolerance = 0.000000500001

        with gzip.open(
            score_file, "rt"
        ) as src, gzip.open(
            work / "per_graph_comparison.csv.gz",
            "wt", newline=""
        ) as dst:

            output_fields = fields + [
                "lor_score",
                "delta",
                "abs_delta",
                "within_lor_rounding_tolerance",
            ]

            writer = csv.DictWriter(
                dst, fieldnames=output_fields
            )
            writer.writeheader()

            for r in csv.DictReader(src):
                key = (
                    r["task"], r["explainer"],
                    int(r["test_position"]),
                )

                assert key not in seen
                seen.add(key)

                old = lor_graphs[key]

                metadata_mismatches += int(any(
                    r[k] != old[k]
                    for k in (
                        "y", "n_nodes",
                        "n_gt_nodes", "kind",
                    )
                ))

                prediction_mismatches += int(
                    r["pred"] != old["pred"]
                )

                delta = (
                    float(r["score"])
                    - float(old["score"])
                )

                error = abs(delta)
                match = error <= tolerance

                c = comparison[
                    r["task"],
                    r["explainer"],
                    r["kind"],
                ]

                c["n"] += 1
                c["sum_absolute_error"] += error
                c["max_absolute_error"] = max(
                    c["max_absolute_error"], error
                )
                c["outside_lor_rounding_tolerance"] += (
                    int(not match)
                )

                writer.writerow({
                    **r,
                    "lor_score": old["score"],
                    "delta": repr(delta),
                    "abs_delta": repr(error),
                    "within_lor_rounding_tolerance": match,
                })

        assert seen == set(lor_graphs)

        if metadata_mismatches:
            raise RuntimeError(
                "Cross-environment molecular metadata "
                "alignment failed."
            )

        per_graph_summary = []

        for (task, method, kind), r in comparison.items():
            per_graph_summary.append({
                "task": task,
                "explainer": method,
                "kind": kind,
                "n": r["n"],
                "MAE": (
                    r["sum_absolute_error"] / r["n"]
                    if r["n"] else None
                ),
                "max_absolute_error": (
                    r["max_absolute_error"]
                ),
                "outside_lor_rounding_tolerance": (
                    r["outside_lor_rounding_tolerance"]
                ),
            })

        write_csv(
            work / "per_graph_agreement_summary.csv",
            per_graph_summary,
        )

        # Run the original independent robustness
        # scripts using only reconstructed Modal inputs.
        env = os.environ.copy()

        env.update({
            "BXAIC_UPSTREAM": str(upstream),
            "BXAIC_PHASE3": str(phase3),
            "PYTHONPATH": str(cached),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MPLBACKEND": "Agg",
        })

        for script in [
            "p4_build.py",
            "p4_analyze.py",
            "p4_figures.py",
        ]:

            print("Executing", script, flush=True)

            log_path = logs / f"{script}.log"

            with log_path.open("w") as handle:
                result = subprocess.run(
                    [
                        sys.executable,
                        str(robustness / "scripts" / script),
                    ],
                    cwd=str(robustness),
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    timeout=2400,
                )

            print(
                log_path.read_text(
                    errors="replace"
                )[-5000:],
                flush=True,
            )

            if result.returncode != 0:
                raise RuntimeError(
                    f"{script} failed: "
                    f"{result.returncode}"
                )

        validation = json.loads(
            (results / "validation.json").read_text()
        )

        assert validation["ne_checked"] == 136428
        assert validation["se_checked"] == 73572

        evaluator_valid = (
            validation["ne_mismatch"] == 0
            and validation["kind_mismatch"] == 0
            and validation["se_max_abs_diff"] <= 1e-6
        )

        summary = {
            "phase": "5F-B/C",
            "status": "ANALYSIS_COMPLETE",
            "artifact_checksums_verified": len(integrity),
            "upstream_checksums_verified": True,
            "persistent_combinations_verified": 42,
            "unique_test_positions": len(graph_identity),
            "per_graph_records": total,
            "NE_records": counts["NE"],
            "SE_records": counts["SE"],
            "cross_environment_metadata_mismatches": (
                metadata_mismatches
            ),
            "cross_environment_prediction_mismatches": (
                prediction_mismatches
            ),
            "weighted_F1_cells_checked": len(cells),
            "max_internal_f1_difference": max(
                r["f1_internal_abs_delta"] for r in cells
            ),
            "max_cross_environment_f1_difference": max(
                r["f1_cross_environment_abs_delta"]
                for r in cells
            ),
            "fresh_checkpoint_inference_performed": False,
            "lor_per_graph_reporting_precision": 6,
            "lor_score_rounding_tolerance": tolerance,
            "per_graph_records_outside_tolerance": sum(
                r["outside_lor_rounding_tolerance"]
                for r in per_graph_summary
            ),
            "modal_evaluator_validation": validation,
            "modal_evaluator_validation_passed": (
                evaluator_valid
            ),
            "new_explanation_extractions": 0,
            "gpu_requested": False,
            "robustness_summary": json.loads(
                (results / "summary.json").read_text()
            ),
            "runtime_seconds": (
                time.perf_counter() - started
            ),
        }

        # Export compact derived artifacts only.
        # Do not include raw masks or the large atom cache.
        bundle = work / "phase5f_bundle"
        bundle.mkdir()

        shutil.copytree(
            results,
            bundle / "robustness_results",
        )

        shutil.copytree(
            robustness / "figures",
            bundle / "figures",
        )

        shutil.copytree(logs, bundle / "logs")

        shutil.copy2(
            score_file,
            bundle / "modal_per_graph_scores.csv.gz",
        )

        for name in [
            "artifact_integrity.csv",
            "full_precision_cell_comparison.csv",
            "per_graph_comparison.csv.gz",
            "per_graph_agreement_summary.csv",
        ]:
            shutil.copy2(work / name, bundle / name)

        (bundle / "validation_summary.json").write_text(
            json.dumps(summary, indent=2)
        )

        manifest = {
            str(p.relative_to(bundle)): digest(p)
            for p in sorted(bundle.rglob("*"))
            if p.is_file()
        }

        (bundle / "SHA256SUMS.json").write_text(
            json.dumps(manifest, indent=2)
        )

        archive = work / "phase5f_robustness.zip"

        with zipfile.ZipFile(
            archive, "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as z:

            for p in sorted(bundle.rglob("*")):
                if p.is_file():
                    z.write(
                        p,
                        arcname=str(p.relative_to(bundle)),
                    )

        remote = MOUNT / "phase5f"
        remote.mkdir(exist_ok=True)

        archive_sha = digest(archive)

        # Content-addressed output preserves prior runs.
        archive_name = (
            f"phase5f_robustness_{archive_sha[:12]}.zip"
        )

        shutil.copy2(
            archive, remote / archive_name
        )

        delivery = {
            "archive": f"phase5f/{archive_name}",
            "archive_bytes": archive.stat().st_size,
            "archive_sha256": archive_sha,
            "summary": summary,
        }

        (remote / "latest_delivery.json").write_text(
            json.dumps(delivery, indent=2)
        )

        volume.commit()

        print(
            json.dumps(delivery, indent=2),
            flush=True,
        )

        return delivery


@app.local_entrypoint()
def main(download_only: bool = False):
    import zipfile

    local = ROOT / "modal_app/results/phase5f"
    local.mkdir(parents=True, exist_ok=True)

    if download_only:
        # Recover a completed remote result without
        # launching another scientific analysis.
        delivery = json.loads(
            b"".join(
                volume.read_file(
                    "phase5f/latest_delivery.json"
                )
            )
        )

    else:
        delivery = validate_robustness.remote()

    summary = delivery["summary"]

    archive = local / Path(
        delivery["archive"]
    ).name

    temporary = archive.with_suffix(".partial")

    with temporary.open("wb") as f:
        for chunk in volume.read_file(
            delivery["archive"]
        ):
            f.write(chunk)

    if digest(temporary) != delivery["archive_sha256"]:
        raise RuntimeError(
            "Downloaded archive checksum mismatch."
        )

    temporary.replace(archive)

    destination = local / (
        "validated_" + delivery["archive_sha256"][:12]
    )

    destination.mkdir(exist_ok=True)

    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (
                destination / member.filename
            ).resolve()

            if not target.is_relative_to(
                destination.resolve()
            ):
                raise RuntimeError(
                    "Unsafe archive member."
                )

        z.extractall(destination)

    manifest = json.loads(
        (destination / "SHA256SUMS.json").read_text()
    )

    for name, expected in manifest.items():
        if digest(destination / name) != expected:
            raise RuntimeError(
                f"Extracted checksum mismatch: {name}"
            )

    (local / "latest_delivery.json").write_text(
        json.dumps(delivery, indent=2)
    )

    print(json.dumps(summary, indent=2))
    print("Verified downloaded files:", len(manifest))
    print("Output directory:", destination)

    if not summary["modal_evaluator_validation_passed"]:
        raise RuntimeError(
            "Robustness outputs retained, but independent "
            "evaluator agreement requires investigation."
        )

    print("PHASE 5F-B/C EXECUTION COMPLETE")