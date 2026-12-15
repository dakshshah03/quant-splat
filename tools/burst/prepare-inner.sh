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
# opencv-python and opencv-python-headless both install cv2/; reinstall the headless
# one so removing the old package cannot leave cv2 half-deleted.
"$uv" sync --locked --reinstall-package opencv-python-headless

echo "== import check (CPU; GPU jobs use the host driver via --nv)"
LD_LIBRARY_PATH=/usr/local/cuda/compat:${LD_LIBRARY_PATH:-} .venv/bin/python - <<'EOF'
import cv2, torch, torchao, diff_gaussian_rasterization  # noqa: F401
import pointops  # noqa: F401  (ReSplat kNN CUDA extension, built by uv sync)
print("cv2", cv2.__version__)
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

hf() { "$uv" run --no-project --with "huggingface_hub>=0.30" hf "$@"; }

echo "== DepthSplat checkpoint (MODEL_ZOO.md) and RE10K (shared with MVSplat)"
D="$PROJECT/src/models/depthsplat"
DS_CKPT="depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth"
mkdir -p "$D/pretrained" "$D/datasets"
if [ ! -s "$D/pretrained/$DS_CKPT" ]; then
  hf download haofeixu/depthsplat "$DS_CKPT" --local-dir "$D/pretrained"
fi
ls -l "$D/pretrained/$DS_CKPT"
if [ ! -e "$D/datasets/re10k" ]; then
  ln -s "$(readlink -f "$M/datasets/re10k")" "$D/datasets/re10k"
fi
ls -l "$D/datasets/re10k/test" | head -5

echo "== ReSplat checkpoint (MODEL_ZOO.md) and RE10K (shared with MVSplat)"
R="$PROJECT/src/models/resplat"
RS_CKPT="resplat-base-re10k-256x256-view2-b90d1b53.pth"
mkdir -p "$R/pretrained" "$R/datasets"
if [ ! -s "$R/pretrained/$RS_CKPT" ]; then
  hf download haofeixu/resplat "$RS_CKPT" --local-dir "$R/pretrained"
fi
sha256sum "$R/pretrained/$RS_CKPT" | grep -q '^b90d1b53' || { echo "ReSplat checksum mismatch"; exit 1; }
ls -l "$R/pretrained/$RS_CKPT"
if [ ! -e "$R/datasets/re10k" ]; then
  ln -s "$(readlink -f "$M/datasets/re10k")" "$R/datasets/re10k"
fi

echo "== AnySplat checkpoint (lhjiang/anysplat)"
A="$PROJECT/src/models/anysplat"
mkdir -p "$A/checkpoints"
if [ ! -s "$A/checkpoints/model.safetensors" ]; then
  hf download lhjiang/anysplat model.safetensors config.json --local-dir "$A/checkpoints"
fi
ls -l "$A/checkpoints"

echo "== AnySplat image folders from the RE10K test scenes"
if [ ! -d "$PROJECT/datasets/anysplat_re10k" ]; then
  .venv/bin/python tools/burst/re10k_to_images.py \
    --re10k "$M/datasets/re10k" --index "$M/assets/evaluation_index_re10k.json" \
    --out "$PROJECT/datasets/anysplat_re10k" --scenes 20
fi
ls "$PROJECT/datasets/anysplat_re10k" | head -5

echo "== gsplat CUDA extension for AnySplat (cached in TORCH_EXTENSIONS_DIR)"
# torch is cu134 but the container's toolkit is CUDA 12.9, which torch refuses for
# extension builds. Put the pip CUDA 13.4 compiler next to torch's own cu13 headers and
# libraries in .venv (the same toolkit diff-gaussian-rasterization builds with).
# `uv sync` removes these again; this step reinstalls them on every prepare.
"$uv" pip install --python .venv/bin/python \
  "nvidia-cuda-nvcc==13.4.*" "nvidia-cuda-crt==13.4.*" "nvidia-nvvm==13.4.*" \
  "nvidia-cuda-runtime==13.4.*" "nvidia-cuda-cccl>=13.3"
CU13="$(.venv/bin/python -c 'import nvidia, os; print(next(os.path.join(p, "cu13") for p in nvidia.__path__ if os.path.isdir(os.path.join(p, "cu13"))))')"
[ -e "$CU13/lib/libcudart.so" ] || ln -s libcudart.so.13 "$CU13/lib/libcudart.so"
export CUDA_HOME="$CU13" TORCH_EXTENSIONS_DIR="$CACHE/torch_extensions"
mkdir -p "$TORCH_EXTENSIONS_DIR"
echo "CUDA_HOME=$CUDA_HOME"; "$CUDA_HOME/bin/nvcc" --version | tail -2
PATH="$PROJECT/.venv/bin:$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH=/usr/local/cuda/compat:${LD_LIBRARY_PATH:-} \
  .venv/bin/python -c "from gsplat.cuda import _backend; print('gsplat ext:', _backend._C)" \
  || echo "WARNING: gsplat prebuild failed on the CPU node; the first AnySplat GPU run will build it"
