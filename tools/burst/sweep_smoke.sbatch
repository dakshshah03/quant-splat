#!/bin/bash
# Smoke test: every target x precision on 1 scene, plus a 1-scene outlier scan, for all
# three models, into outputs/smoke/. Keeps going past a failing model; exits 1 if any failed.
#SBATCH --job-name=qs-sweep-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=03:00:00
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export NUM_SCENES=1 OUTLIER_SCENES=1 OUT_ROOT=outputs/smoke
failed=""
for m in mvsplat depthsplat anysplat resplat; do
  echo "######## $m"
  MODEL=$m bash tools/burst/sweep.sbatch || failed="$failed $m"
done
echo "failed models:${failed:- none}"
[ -z "$failed" ]
