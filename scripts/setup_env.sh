#!/bin/bash
# Create the CPU-only environment used for every run in this repository (Python 3.10, torch 2.2.2+cpu, PyG 2.5.3).
set -euo pipefail
cd "$(dirname "$0")/.."
uv venv --python 3.10 venv
. venv/bin/activate
uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r env/requirements.lock.txt
python -c "import torch, torch_geometric, captum; print(torch.__version__, torch_geometric.__version__, captum.__version__)"
