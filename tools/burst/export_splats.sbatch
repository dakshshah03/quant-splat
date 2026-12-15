#!/bin/bash
# GPU job: per-scene .ply splats for one model at fp32, fp16, fp8 and int8 (everything
# quantized), via tools/export_splats.py. Submit the per-model wrappers
# (export_splats_<model>.sbatch), which set MODEL. Finished precisions are skipped, so
# resubmitting after a timeout or node loss picks up where it stopped.
# Env: MODEL, NUM_SCENES (20), PRECISIONS ("fp32 fp16 fp8 int8"), OUT_ROOT (outputs).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f PREP_OK ] || { echo "PREP_OK missing: run prepare.sbatch first"; exit 1; }
: "${MODEL:?set MODEL=mvsplat|depthsplat|anysplat|resplat}"
NUM_SCENES="${NUM_SCENES:-20}"
PRECISIONS="${PRECISIONS:-fp32 fp16 fp8 int8}"
EXTRA=""
case "$MODEL" in
  mvsplat)    WEIGHTS=src/models/mvsplat/checkpoints/re10k.ckpt; EXPERIMENT=re10k ;;
  depthsplat) WEIGHTS=src/models/depthsplat/pretrained/depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth; EXPERIMENT=re10k ;;
  resplat)    WEIGHTS=src/models/resplat/pretrained/resplat-base-re10k-256x256-view2-b90d1b53.pth; EXPERIMENT=re10k_view2 ;;
  anysplat)   WEIGHTS=src/models/anysplat/checkpoints/model.safetensors; EXPERIMENT=dl3dv
              EXTRA="--data-dir datasets/anysplat_re10k" ;;
  *) echo "unknown MODEL=$MODEL"; exit 1 ;;
esac
OUT="${OUT_ROOT:-outputs}/splats/$MODEL"
export TORCH_EXTENSIONS_DIR="$(cd .. && pwd)/qs-cache/torch_extensions"
hostname -f; date -Is
singularity exec --nv /share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif bash -c "
  set -euo pipefail
  CU13=\$(.venv/bin/python -c 'import nvidia, os; print(next((os.path.join(p, \"cu13\") for p in nvidia.__path__ if os.path.isfile(os.path.join(p, \"cu13\", \"bin\", \"nvcc\"))), \"\"))')
  if [ -n \"\$CU13\" ]; then export CUDA_HOME=\"\$CU13\"; fi
  export PATH=\"$PWD/.venv/bin:\${CUDA_HOME:+\$CUDA_HOME/bin:}\$PATH\" TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR
  .venv/bin/python tools/export_splats.py --model $MODEL --experiment $EXPERIMENT --weights $WEIGHTS \
    --max-scenes $NUM_SCENES --precisions $PRECISIONS --out-dir $OUT $EXTRA
"
du -sh "$OUT"/* || true
date -Is
