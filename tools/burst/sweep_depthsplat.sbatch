#!/bin/bash
# Full sweep + outlier scan for depthsplat. See sweep.sbatch.
#SBATCH --job-name=qs-sweep-depthsplat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=08:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export MODEL=depthsplat
exec bash tools/burst/sweep.sbatch
