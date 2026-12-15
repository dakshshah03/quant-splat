#!/bin/bash
# One-scene check of the ReSplat sweep (all targets and precisions) and outlier scan.
#SBATCH --job-name=qs-smoke-resplat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:30:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export MODEL=resplat NUM_SCENES=1 OUTLIER_SCENES=1 OUT_ROOT=outputs/smoke
exec bash tools/burst/sweep.sbatch
