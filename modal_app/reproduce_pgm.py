"""Phase 5C: Independent B-XAIC PAINS PGMExplainer reproduction."""

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]

app = modal.App("bxaic-independent-reproduction")

# Reuse the successful Phase 5A image configuration.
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

@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=7200,
    retries=0,
    max_containers=1,
)
def reproduce_pains_pgm():
    import hashlib
    import os
    import platform
    import shutil
    import subprocess
    import sys
    import tempfile
    import time

    started = time.perf_counter()
    work = Path(tempfile.mkdtemp(prefix="bxaic-modal-"))

    logs = {}
    report = {
        "phase": "5C",
        "task": "PAINS",
        "explainer": "PGMExplainer",
        "status": "STARTED",
        "platform": platform.platform(),
        "python": sys.version,
        "fresh_execution": True,
        "gpu_requested": False,
    }

    def run(name, command, cwd, timeout=600):
        print(f"\n=== {name} ===", flush=True)

        process = subprocess.run(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
        )

        logs[name] = process.stdout
        print(process.stdout[-6000:], flush=True)

        if process.returncode != 0:
            raise RuntimeError(
                f"{name} failed: exit={process.returncode}"
            )

    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
    })

    try:
        shutil.copytree(
            "/research_input",
            work,
            dirs_exist_ok=True,
        )

        (work / "logs").mkdir()
        (work / "results").mkdir()

        upstream = work / "external" / "B-XAIC"

        env["BXAIC_UPSTREAM"] = str(upstream)
        env["PYTHONPATH"] = str(upstream) + os.pathsep + str(work / "scripts")

        # Fetch pinned upstream code, model weights and data.
        # bash -e prevents silent continuation after failures.
        run(
            "fetch_artifacts",
            ["bash", "-e", "scripts/fetch_artifacts.sh"],
            work,
            timeout=600,
        )

        run(
            "verify_upstream_checksums",
            [
                "sha256sum",
                "-c",
                str(work / "manifests/upstream_inputs.sha256"),
            ],
            upstream,
            timeout=180,
        )

        output = upstream / "out"
        output.mkdir(exist_ok=True)

        tag = "PAINS_PGMExplainer"

        mask = output / f"{tag}.pt"
        scores = output / f"{tag}_res.pt"

        if mask.exists() or scores.exists():
            raise RuntimeError(
                "Unexpected cached experimental artifacts."
            )

        run(
            "extract_PAINS_PGMExplainer",
            [
                sys.executable,
                str(work / "scripts/timed.py"),
                sys.executable,
                str(work / "scripts/run_pgm.py"),
                "--model_path",
                "models_weights/PAINS_0_GIN.pt",
                "--save_path",
                f"out/{tag}.pt",
                "--explainer_type",
                "PGMExplainer",
                "--explanation_type",
                "phenomenon",
                "--node_mask_type",
                "object",
                "--edge_mask_type",
                "none",
            ],
            upstream,
            timeout=6000,
        )

        if not mask.is_file() or mask.stat().st_size == 0:
            raise RuntimeError("Attribution mask missing.")

        run(
            "evaluate_PAINS_PGMExplainer",
            [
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
            ],
            upstream,
            timeout=600,
        )

        if not scores.is_file() or scores.stat().st_size == 0:
            raise RuntimeError("Evaluation scores missing.")

        run(
            "dependency_inventory",
            [sys.executable, "-m", "pip", "freeze"],
            work,
            timeout=60,
        )

        def sha256(path):
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(
                    lambda: handle.read(1024 * 1024), b""
                ):
                    digest.update(chunk)
            return digest.hexdigest()

        report.update({
            "status": "EXECUTION_COMPLETE",
            "upstream_checksums_verified": True,
            "mask_bytes": mask.stat().st_size,
            "mask_sha256": sha256(mask),
            "score_bytes": scores.stat().st_size,
            "score_sha256": sha256(scores),
            "scientific_parity_verified": False,
        })

        return {
            "report": report,
            "logs": logs,
            "scores": scores.read_bytes(),
        }

    except Exception as exc:
        report.update({
            "status": "FAILED",
            "error": str(exc),
        })
        return {
            "report": report,
            "logs": logs,
            "scores": None,
        }

    finally:
        report["runtime_seconds"] = (
            time.perf_counter() - started
        )


@app.local_entrypoint()
def main():
    result = reproduce_pains_pgm.remote()

    destination = (
        ROOT / "modal_app/results/phase5c_pains_pgm"
    )

    destination.mkdir(parents=True, exist_ok=True)

    (destination / "report.json").write_text(
        json.dumps(result["report"], indent=2),
        encoding="utf-8",
    )

    for name, content in result["logs"].items():
        (destination / f"{name}.log").write_text(
            content,
            encoding="utf-8",
        )

    if result["scores"] is not None:
        (destination / "PAINS_PGMExplainer_res.pt").write_bytes(
            result["scores"]
        )

    print(json.dumps(result["report"], indent=2))
    print(f"Results saved to: {destination}")

    if result["report"]["status"] != "EXECUTION_COMPLETE":
        raise SystemExit(1)