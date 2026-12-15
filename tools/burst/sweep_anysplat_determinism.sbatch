#!/bin/bash
# Is AnySplat's FP32 output repeatable? Two checks, ~20 scenes each:
#  1. The unmodified model again, against the FP32 run cached by sweep_anysplat.sbatch
#     (outputs/sweeps/anysplat): the noise floor of the existing results.
#  2. A fresh baseline + repeat with PyTorch deterministic algorithms, no TF32 and a
#     fixed seed (outputs/determinism/sweeps/anysplat), plus fp16 on frame_blocks, to
#     see whether the differences come from GPU kernels or from the model itself.
#SBATCH --job-name=qs-anysplat-determinism
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=03:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export MODEL=anysplat SKIP_OUTLIERS=1
[ -f outputs/sweeps/anysplat/fp32_preds.pt ] || { echo "run sweep_anysplat.sbatch first"; exit 1; }
TARGETS=fp32_repeat bash tools/burst/sweep.sbatch
TARGETS="fp32_repeat encoder.aggregator.frame_blocks" PRECISIONS=fp16 DETERMINISTIC=1 \
  OUT_ROOT=outputs/determinism bash tools/burst/sweep.sbatch
