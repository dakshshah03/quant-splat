#!/bin/bash
#SBATCH --job-name=qs-int8-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:40:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export TORCH_EXTENSIONS_DIR="$(cd .. && pwd)/qs-cache/torch_extensions"
singularity exec --nv /share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif bash -c "
  CU13=\$(.venv/bin/python -c 'import nvidia, os; print(next((os.path.join(p, \"cu13\") for p in nvidia.__path__ if os.path.isfile(os.path.join(p, \"cu13\", \"bin\", \"nvcc\"))), \"\"))')
  if [ -n \"\$CU13\" ]; then export CUDA_HOME=\"\$CU13\"; fi
  export PATH=\"$PWD/.venv/bin:\${CUDA_HOME:+\$CUDA_HOME/bin:}\$PATH\" TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR
  .venv/bin/python tools/burst/debug/int8_bench.py --skip-micro
"
