#!/bin/bash
# GPU job: per-module fp16 / fp8 / int8 sweep for one model, then the FP32 outlier scan.
# `burst submit` runs sbatch in the remote terminal, so variables set on your laptop do
# not reach the job. Submit the per-model wrappers, which set MODEL and call this file:
#   burst submit tools/burst/sweep_mvsplat.sbatch    --directory <checkout> --partition c12m85-a100-1
#   burst submit tools/burst/sweep_depthsplat.sbatch --directory <checkout> --partition c12m85-a100-1
#   burst submit tools/burst/sweep_anysplat.sbatch   --directory <checkout> --partition c12m85-a100-1
#   burst submit tools/burst/sweep_resplat.sbatch    --directory <checkout> --partition c12m85-a100-1
#   burst submit tools/burst/sweep_smoke.sbatch      --directory <checkout> --partition c12m85-a100-1
# Finished runs are skipped, so resubmitting after a timeout picks up where it stopped.
# Env the wrappers may set: MODEL, NUM_SCENES (20), OUTLIER_SCENES (10), TARGET_DEPTH,
#   PRECISIONS ("fp16 fp8 int8"), SKIP_OUTLIERS=1, OUT_ROOT (outputs), WEIGHTS, EXPERIMENT,
#   DATA_DIR (AnySplat; default datasets/anysplat_re10k from prepare.sbatch),
#   TARGETS (space-separated sweep targets; default: discovered), DETERMINISTIC=1.
# A100 has no fp8 tensor cores, so fp8 runs are simulated (applied_precision=fp8_sim).
#SBATCH --job-name=qs-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=08:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f PREP_OK ] || { echo "PREP_OK missing: run prepare.sbatch first"; exit 1; }
: "${MODEL:?set MODEL=mvsplat|depthsplat|anysplat|resplat}"
NUM_SCENES="${NUM_SCENES:-20}"
OUTLIER_SCENES="${OUTLIER_SCENES:-10}"
PRECISIONS="${PRECISIONS:-fp16 fp8 int8}"

EXTRA=""
case "$MODEL" in
  mvsplat)
    WEIGHTS="${WEIGHTS:-src/models/mvsplat/checkpoints/re10k.ckpt}"
    EXPERIMENT="${EXPERIMENT:-re10k}" ;;
  depthsplat)
    WEIGHTS="${WEIGHTS:-src/models/depthsplat/pretrained/depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth}"
    EXPERIMENT="${EXPERIMENT:-re10k}" ;;
  resplat)
    WEIGHTS="${WEIGHTS:-src/models/resplat/pretrained/resplat-base-re10k-256x256-view2-b90d1b53.pth}"
    EXPERIMENT="${EXPERIMENT:-re10k_view2}" ;;
  anysplat)
    WEIGHTS="${WEIGHTS:-src/models/anysplat/checkpoints/model.safetensors}"
    EXPERIMENT="${EXPERIMENT:-dl3dv}"
    DATA_DIR="${DATA_DIR:-datasets/anysplat_re10k}"
    [ -d "$DATA_DIR" ] || { echo "AnySplat images not found: $DATA_DIR (run prepare.sbatch)"; exit 1; }
    EXTRA="--data-dir $DATA_DIR" ;;
  *) echo "unknown MODEL=$MODEL"; exit 1 ;;
esac
[ -s "$WEIGHTS" ] || { echo "weights not found: $WEIGHTS"; exit 1; }
if [ -n "${TARGET_DEPTH:-}" ]; then EXTRA="$EXTRA --target-depth $TARGET_DEPTH"; fi
if [ -n "${TARGETS:-}" ]; then EXTRA="$EXTRA --targets $TARGETS"; fi
if [ -n "${DETERMINISTIC:-}" ]; then EXTRA="$EXTRA --deterministic"; fi

OUT_ROOT="${OUT_ROOT:-outputs}"
OUT="$OUT_ROOT/sweeps/$MODEL"
OUTLIERS="$OUT_ROOT/outliers/$MODEL"
# gsplat (AnySplat) compiles its CUDA extension once into this cache (see prepare-inner.sh).
export TORCH_EXTENSIONS_DIR="$(cd .. && pwd)/qs-cache/torch_extensions"
mkdir -p "$TORCH_EXTENSIONS_DIR"
hostname -f; date -Is
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
singularity exec --nv /share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif bash -c "
  set -euo pipefail
  # gsplat needs a CUDA 13.4 toolkit if it has to (re)build; prepare-inner.sh installs one in .venv.
  CU13=\$(.venv/bin/python -c 'import nvidia, os; print(next((os.path.join(p, \"cu13\") for p in nvidia.__path__ if os.path.isfile(os.path.join(p, \"cu13\", \"bin\", \"nvcc\"))), \"\"))')
  if [ -n \"\$CU13\" ]; then export CUDA_HOME=\"\$CU13\"; fi
  export PATH=\"$PWD/.venv/bin:\${CUDA_HOME:+\$CUDA_HOME/bin:}\$PATH\" TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR
  .venv/bin/python tools/sweep.py --model $MODEL --experiment $EXPERIMENT --weights $WEIGHTS \
    --max-scenes $NUM_SCENES --precisions $PRECISIONS --out-dir $OUT $EXTRA
  if [ -z '${SKIP_OUTLIERS:-}' ] && [ ! -f $OUTLIERS/outliers.json ]; then
    .venv/bin/python tools/outliers.py --model $MODEL --experiment $EXPERIMENT --weights $WEIGHTS \
      --num-scenes $OUTLIER_SCENES --include-conv --out-dir $OUTLIERS ${DATA_DIR:+--data-dir $DATA_DIR}
  fi
"
ls -l "$OUT" "$OUTLIERS" || true
date -Is
