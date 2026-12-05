"""Phase 5D: independent parallel B-XAIC reproduction."""

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]

app = modal.App("bxaic-phase5f-mask-recovery")

volume = modal.Volume.from_name(
    "bxaic-phase5d-artifacts",
    create_if_missing=True,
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


@app.function(
    image=image,
    volumes=MOUNT,
    cpu=1,
    memory=2048,
    timeout=900,
    retries=0,
    max_containers=1,
)
def prepare_cache():
    import os
    import shutil
    import subprocess
    import tempfile

    volume.reload()

    marker = CACHE / "READY.json"

    if marker.exists():
        subprocess.run(
            [
                "sha256sum",
                "-c",
                "/research_input/manifests/upstream_inputs.sha256",
            ],
            cwd=str(CACHE / "external/B-XAIC"),
            check=True,
        )
        return {"status": "CACHE_READY", "reused": True}

    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)

        shutil.copytree(
            "/research_input",
            work,
            dirs_exist_ok=True,
        )

        (work / "logs").mkdir(exist_ok=True)

        env = os.environ.copy()

        env["BXAIC_UPSTREAM"] = str(
            work / "external/B-XAIC"
        )

        execute(
            ["bash", "-e", "scripts/fetch_artifacts.sh"],
            work,
            env,
            work / "logs/fetch.log",
            600,
        )

        upstream = work / "external/B-XAIC"

        execute(
            [
                "sha256sum",
                "-c",
                str(work / "manifests/upstream_inputs.sha256"),
            ],
            upstream,
            env,
            work / "logs/checksums.log",
            120,
        )

        if CACHE.exists():
            shutil.rmtree(CACHE)

        CACHE.mkdir(parents=True)

        shutil.copytree(
            work / "external",
            CACHE / "external",
            ignore=shutil.ignore_patterns(
                "out", "__pycache__", "*.pyc", ".git"
            ),
        )

        shutil.copytree(
            work / "logs",
            CACHE / "logs",
        )

        marker.write_text(
            json.dumps({
                "status": "READY",
                "upstream_checksums_verified": True,
            }, indent=2),
            encoding="utf-8",
        )

        volume.commit()

    return {"status": "CACHE_READY", "reused": False}


def run_experiment(task, explainer):
    import os
    import re
    import shutil
    import subprocess
    import sys
    import tempfile
    import time

    started = time.perf_counter()

    tag = f"{task}_{explainer}"

    volume.reload()

    destination = RUNS / tag
    destination.mkdir(parents=True, exist_ok=True)

    report_path = destination / "report.json"

    if report_path.exists():
        previous = json.loads(
            report_path.read_text(encoding="utf-8")
        )

        mask_path = destination / f"{tag}.pt"
        scores_path = destination / f"{tag}_res.pt"

        if (
            previous.get("status") == "COMPLETE"
            and mask_path.exists()
            and scores_path.exists()
            and checksum(mask_path) == previous.get("mask_sha256")
            and checksum(scores_path) == previous.get("score_sha256")
        ):
            previous["reused_completed_run"] = True
            return previous

    report = {
        "task": task,
        "explainer": explainer,
        "status": "STARTED",
        "gpu_requested": False,
        "python": sys.version,
        "fresh_execution": True,
    }

    try:
        with tempfile.TemporaryDirectory(
            prefix=f"bxaic-{tag}-"
        ) as temp:

            work = Path(temp)

            shutil.copytree(
                "/research_input",
                work,
                dirs_exist_ok=True,
            )

            (work / "logs").mkdir(exist_ok=True)

            upstream = work / "external/B-XAIC"

            shutil.copytree(
                CACHE / "external/B-XAIC",
                upstream,
                ignore=shutil.ignore_patterns(
                    "out", "__pycache__", "*.pyc"
                ),
            )

            out = upstream / "out"
            out.mkdir(exist_ok=True)

            env = os.environ.copy()
            env.update({
                "BXAIC_UPSTREAM": str(upstream),
                "PYTHONPATH": (
                    str(upstream)
                    + os.pathsep
                    + str(work / "scripts")
                ),
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MPLBACKEND": "Agg",
            })

            pgm = explainer == "PGMExplainer"

            entry = (
                str(work / "scripts/run_pgm.py")
                if pgm else "extract_explanations.py"
            )

            extract = [
                sys.executable,
                str(work / "scripts/timed.py"),
                sys.executable,
                entry,
                "--model_path",
                f"models_weights/{task}_0_GIN.pt",
                "--save_path",
                f"out/{tag}.pt",
                "--explainer_type",
                explainer,
                "--explanation_type",
                "phenomenon",
                "--node_mask_type",
                "object" if pgm else "attributes",
                "--edge_mask_type",
                "none",
            ]

            extract_log = execute(
                extract,
                upstream,
                env,
                destination / "extract.log",
                5400 if pgm else 900,
            )

            if "5000/5000 explanations" not in extract_log:
                raise RuntimeError(
                    "Expected explanation count not confirmed."
                )

            mask = out / f"{tag}.pt"

            if not mask.is_file() or not mask.stat().st_size:
                raise RuntimeError("Missing attribution mask.")

            evaluate = [
                sys.executable,
                str(work / "scripts/timed.py"),
                sys.executable,
                "evaluate_explanations.py",
                "--explanations_path",
                f"out/{tag}.pt",
                "--mask_to_eval",
                "node",
                "--save_path",
                f"out/{tag}_res.pt",
            ]

            evaluation_log = execute(
                evaluate,
                upstream,
                env,
                destination / "evaluate.log",
                600,
            )

            scores = out / f"{tag}_res.pt"

            if not scores.is_file() or not scores.stat().st_size:
                raise RuntimeError("Missing evaluation scores.")

            ne = re.search(
                r"(?m)^Empty:\s*([\d.]+)\s*\|\s*Avg:\s*([\d.]+)",
                evaluation_log,
            )

            se = re.search(
                r"(?m)^Non empty:\s*([\d.]+)\s*\|\s*Avg:\s*([\d.]+)",
                evaluation_log,
            )

            if ne is None or se is None:
                raise RuntimeError(
                    "Could not parse scientific metrics."
                )

            shutil.copy2(mask, destination / mask.name)
            shutil.copy2(scores, destination / scores.name)

            report.update({
                "status": "COMPLETE",
                "n_explanations": 5000,
                "NE": float(ne.group(2)),
                "SE": float(se.group(2)),
                "NE_eligible_fraction": float(ne.group(1)),
                "SE_eligible_fraction": float(se.group(1)),
                "mask_bytes": mask.stat().st_size,
                "score_bytes": scores.stat().st_size,
                "mask_sha256": checksum(mask),
                "score_sha256": checksum(scores),
                "scientific_parity_verified": False,
            })

    except Exception as exc:
        report.update({
            "status": "FAILED",
            "error": repr(exc),
        })

    report["runtime_seconds"] = (
        time.perf_counter() - started
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    volume.commit()

    print(json.dumps(report, indent=2), flush=True)

    return report


@app.function(
    image=image,
    volumes=MOUNT,
    cpu=2,
    memory=4096,
    timeout=1800,
    retries=0,
    max_containers=6,
    single_use_containers=True,
)
def gradient_worker(task, explainer):
    return run_experiment(task, explainer)


@app.function(
    image=image,
    volumes=MOUNT,
    cpu=2,
    memory=4096,
    timeout=7200,
    retries=0,
    max_containers=3,
    single_use_containers=True,
)
def pgm_worker(task, explainer):
    return run_experiment(task, explainer)



@app.local_entrypoint()
def main():
    output = ROOT / "modal_app/results/phase5f/recovery"
    output.mkdir(parents=True, exist_ok=True)

    cache = prepare_cache.remote()
    print(json.dumps(cache, indent=2))

    jobs = [
        (
            gradient_worker,
            "PAINS",
            "Saliency",
            0.4570,
            0.7727,
        ),
        (
            pgm_worker,
            "PAINS",
            "PGMExplainer",
            0.9896,
            0.5119,
        ),
    ]

    results = []

    for worker, task, method, previous_ne, previous_se in jobs:
        print(
            f"Recovering {task}/{method}",
            flush=True
        )

        result = worker.remote(task, method)

        if result.get("status") != "COMPLETE":
            raise RuntimeError(
                f"Recovery failed: {result}"
            )

        if result.get("n_explanations") != 5000:
            raise RuntimeError(
                f"Unexpected explanation count: {result}"
            )

        for key in ("mask_sha256", "score_sha256"):
            if not result.get(key):
                raise RuntimeError(
                    f"Missing artifact checksum: {key}"
                )

        result["previous_smoke_NE"] = previous_ne
        result["previous_smoke_SE"] = previous_se

        result["recovery_delta_NE"] = (
            result["NE"] - previous_ne
        )

        result["recovery_delta_SE"] = (
            result["SE"] - previous_se
        )

        result["smoke_NE_matches_4dp"] = (
            round(result["NE"], 4)
            == round(previous_ne, 4)
        )

        result["smoke_SE_matches_4dp"] = (
            round(result["SE"], 4)
            == round(previous_se, 4)
        )

        path = output / f"{task}_{method}.json"

        path.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )

        results.append(result)

        print(json.dumps(result, indent=2))

    summary = {
        "phase": "5F-A",
        "status": "RECOVERY_COMPLETE",
        "recovered_combinations": len(results),
        "expected_persistent_combinations": 42,
        "recovered_explanation_count": sum(
            r["n_explanations"] for r in results
        ),
        "new_explanation_evaluations": sum(
            r["n_explanations"]
            for r in results
            if not r.get("reused_completed_run", False)
        ),
        "all_recovered_metrics_match_smoke_4dp": all(
            r["smoke_NE_matches_4dp"]
            and r["smoke_SE_matches_4dp"]
            for r in results
        ),
        "full_volume_integrity_verified": False,
        "persistent_volume": "bxaic-phase5d-artifacts",
        "results": results,
    }

    (output / "recovery_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print("PHASE 5F-A RECOVERY COMPLETE")
