#!/bin/bash
# Fetch the pinned upstream code, checkpoints and dataset into external/B-XAIC, apply the compatibility patch
# and verify checksums. Nothing here is redistributed by this repository.
set -euo pipefail
cd "$(dirname "$0")/.."
UP=external/B-XAIC
CODE_SHA=69efcd74d9e0cfcf0a2f95a72fc8f04ce4275f52
DATA_REV=2d7381c9d18099af2eeeaa040cf80fde494d228c
PROTGNN_SHA=5445ffd01a9ac27aff6cc092a15da97cf18027cd
if [ ! -d "$UP/.git" ]; then git clone https://github.com/mproszewska/B-XAIC "$UP"; fi
git -C "$UP" checkout -q "$CODE_SHA"
git -C "$UP" apply --check "$PWD/patches/bxaic-69efcd7-compat.patch" 2>/dev/null && git -C "$UP" apply "$PWD/patches/bxaic-69efcd7-compat.patch" || echo "compat patch already applied"
mkdir -p "$UP/data" "$UP/libs" "$UP/out" logs
# ProtGNN is imported by the upstream script; with the compat patch a failed import is tolerated for GIN checkpoints.
[ -d "$UP/libs/ProtGNN" ] || { git clone https://github.com/zaixizhang/ProtGNN "$UP/libs/ProtGNN" && git -C "$UP/libs/ProtGNN" checkout -q "$PROTGNN_SHA"; }
BASE=https://huggingface.co/datasets/mproszewska/B-XAIC/resolve/$DATA_REV
for f in data.csv explanations.sdf; do [ -f "$UP/data/$f" ] || curl -L --fail "$BASE/$f" -o "$UP/data/$f"; done
(cd "$UP" && sha256sum -c "$OLDPWD/manifests/upstream_inputs.sha256")
