"""B-XAIC Phase 5A: independent Modal environment verification."""

import json
import time
from pathlib import Path

import modal

app = modal.App("bxaic-molecular-ai-dynamics")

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
)

@app.function(
    image=image,
    cpu=1,
    memory=2048,
    timeout=600,
    retries=0,
)
def verify_environment():
    import sys
    import platform
    import importlib.metadata as metadata

    import torch
    import torch_geometric
    import captum
    import numpy as np
    from rdkit import Chem
    from torch_geometric.nn import GINConv

    started = time.perf_counter()

    packages = [
        "torch",
        "torch-geometric",
        "captum",
        "rdkit",
        "numpy",
        "networkx",
        "scikit-learn",
        "scipy",
        "pandas",
        "tqdm",
    ]

    versions = {
        name: metadata.version(name)
        for name in packages
    }

    torch.manual_seed(123)
    torch.set_num_threads(1)

    molecule = Chem.MolFromSmiles("c1ccccc1")

    assert molecule is not None
    assert molecule.GetNumAtoms() == 6

    layer = GINConv(
        torch.nn.Sequential(
            torch.nn.Linear(11, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 32),
        )
    )

    features = torch.zeros((6, 11))
    features[:, 0] = 1

    edges = []
    for bond in molecule.GetBonds():
        a = bond.GetBeginAtomIdx()
        b = bond.GetEndAtomIdx()
        edges.extend([(a, b), (b, a)])

    edge_index = torch.tensor(
        edges, dtype=torch.long
    ).t().contiguous()

    output = layer(features, edge_index)

    assert output.shape == (6, 32)
    assert torch.isfinite(output).all()
    assert not torch.cuda.is_available()

    # Synthetic diagnostic test, not a reproduced result.
    attribution = np.array(
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    )

    p = attribution / attribution.sum()
    positive = p[p > 0]

    uniformity = float(
        np.exp(-np.sum(positive * np.log(positive)))
        / len(attribution)
    )

    assert np.isclose(uniformity, 0.5)

    return {
        "phase": "5A",
        "status": "PASS",
        "test_type": "synthetic_environment_verification",
        "python": sys.version,
        "platform": platform.platform(),
        "packages": versions,
        "cuda_available": torch.cuda.is_available(),
        "rdkit_test_atoms": molecule.GetNumAtoms(),
        "gin_output_shape": list(output.shape),
        "gin_output_finite": True,
        "uniformity_test_expected": 0.5,
        "uniformity_test_observed": uniformity,
        "runtime_seconds": time.perf_counter() - started,
        "scientific_reproduction_completed": False,
    }


@app.local_entrypoint()
def main():
    result = verify_environment.remote()

    destination = Path(
        "modal_app/results/environment_verification.json"
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2))
    print(f"Report saved to: {destination}")