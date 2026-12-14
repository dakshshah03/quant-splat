#!/bin/bash
# Runs inside the CUDA image from prepare.sbatch. Expects PROJECT, CACHE and the uv caches set.
set -euo pipefail
cd "$PROJECT"
uv="$CACHE/bootstrap/bin/uv"
export UV_PYTHON_BIN_DIR="$CACHE/bin"
# A100 only; the CPU node has no GPU for arch autodetection.
export TORCH_CUDA_ARCH_LIST="8.0"
export MAX_JOBS=16

echo "== uv sync"
"$uv" python install 3.12
"$uv" sync --locked

echo "== import check (CPU; GPU jobs use the host driver via --nv)"
LD_LIBRARY_PATH=/usr/local/cuda/compat:${LD_LIBRARY_PATH:-} .venv/bin/python - <<'EOF'
import torch, torchao, diff_gaussian_rasterization  # noqa: F401
print("torch", torch.__version__, "cuda", torch.version.cuda, "| torchao", torchao.__version__)
EOF

M="$PROJECT/src/models/mvsplat"
mkdir -p "$M/checkpoints" "$M/datasets" "$CACHE/downloads"

echo "== MVSplat checkpoints (public Drive folder from the MVSplat README)"
if [ ! -s "$M/checkpoints/re10k.ckpt" ]; then
  "$uv" run --no-project --with gdown==5.2.0 gdown --folder \
    "https://drive.google.com/drive/folders/14_E_5R6ojOWnLSrSVLVEMHnTiKsfddjU" \
    -O "$CACHE/downloads/mvsplat_ckpts"
  ckpt="$(find "$CACHE/downloads/mvsplat_ckpts" -name re10k.ckpt | head -1)"
  [ -n "$ckpt" ] || { echo "re10k.ckpt not found in the Drive folder"; exit 1; }
  cp "$ckpt" "$M/checkpoints/re10k.ckpt"
fi
ls -l "$M/checkpoints/re10k.ckpt"

echo "== RE10K test subset (pixelSplat's public subset folder from the MVSplat README)"
if [ ! -f "$M/datasets/re10k/test/index.json" ]; then
  if [ ! -s "$CACHE/downloads/pixelsplat_subsets/re10k_subset.zip" ]; then
    "$uv" run --no-project --with gdown==5.2.0 gdown --folder \
      "https://drive.google.com/drive/folders/1joiezNCyQK2BvWMnfwHJpm2V77c7iYGe" \
      -O "$CACHE/downloads/pixelsplat_subsets"
  fi
  ls -la "$CACHE/downloads/pixelsplat_subsets"
  # The image has no unzip; use Python's zipfile.
  (cd "$CACHE/downloads" && "$PROJECT/.venv/bin/python" -m zipfile -e pixelsplat_subsets/re10k_subset.zip .)
  idx="$(find "$CACHE/downloads" -path '*re10k*' -path '*/test/index.json' | head -1)"
  [ -n "$idx" ] || { echo "No re10k */test/index.json after unzip"; exit 1; }
  rm -rf "$M/datasets/re10k"
  ln -s "$(dirname "$(dirname "$idx")")" "$M/datasets/re10k"
fi
ls -l "$M/datasets/re10k/" "$M/datasets/re10k/test" | head -20

echo "== test scenes covered by the evaluation index"
.venv/bin/python - "$M" <<'EOF'
import json, sys
from pathlib import Path
m = Path(sys.argv[1])
scenes = set(json.loads((m / "datasets/re10k/test/index.json").read_text()))
ev = json.loads((m / "assets/evaluation_index_re10k.json").read_text())
usable = [s for s in scenes if ev.get(s) is not None]
print(f"subset test scenes: {len(scenes)} | in evaluation index with views: {len(usable)}")
if not usable:
    sys.exit("No subset scene is in assets/evaluation_index_re10k.json; the analysis would see 0 scenes.")
EOF
