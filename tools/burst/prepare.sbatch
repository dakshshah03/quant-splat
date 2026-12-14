#!/bin/bash
# CPU job: build the uv environment (incl. the CUDA rasterizer, compiled for A100 / sm_80)
# and download the MVSplat RE10K checkpoint plus the small RE10K test subset.
# Submit from the unpacked checkout:  burst submit tools/burst/prepare.sbatch --directory <checkout>
#SBATCH --job-name=qs-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=20G
#SBATCH --time=02:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PROJECT="$PWD"
umask 077
mkdir -p "$PROJECT/../qs-cache"/{pip,uv,python,tmp}
export CACHE="$(cd "$PROJECT/../qs-cache" && pwd)"
export PIP_CACHE_DIR="$CACHE/pip" UV_CACHE_DIR="$CACHE/uv" UV_PYTHON_INSTALL_DIR="$CACHE/python" TMPDIR="$CACHE/tmp"
python3 -m pip install --quiet --target "$CACHE/bootstrap" uv==0.13.7
singularity exec /share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif \
  bash "$PROJECT/tools/burst/prepare-inner.sh"
date -Is > "$PROJECT/PREP_OK"
