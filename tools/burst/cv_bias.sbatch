#!/bin/bash
# GPU job: probe the node, then measure the MVSplat cost-volume INT8 quantize->dequantize bias.
# Submit with:  burst submit tools/burst/cv_bias.sbatch --directory <checkout> --partition c12m85-a100-1
#SBATCH --job-name=qs-cv-bias
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:45:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f PREP_OK ] || { echo "PREP_OK missing: run prepare.sbatch first"; exit 1; }
NUM_SCENES="${NUM_SCENES:-20}"
OUT="outputs/distributions/mvsplat_cv_bias"
hostname -f; date -Is
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
singularity exec --nv /share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif bash -c "
  set -euo pipefail
  .venv/bin/python -c 'import torch, diff_gaussian_rasterization; print(\"torch\", torch.__version__, \"cuda ok:\", torch.cuda.is_available(), torch.cuda.get_device_name())'
  .venv/bin/python tools/analyze_distributions.py \
    --weights src/models/mvsplat/checkpoints/re10k.ckpt \
    --model mvsplat --experiment re10k \
    --num-scenes $NUM_SCENES --bias-only \
    --out-dir $OUT
"
ls -l "$OUT"
date -Is
