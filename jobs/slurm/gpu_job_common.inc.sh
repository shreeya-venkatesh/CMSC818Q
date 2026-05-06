#!/bin/bash

# Shared setup for GPU Slurm jobs.
set -euo pipefail

REPO="/fs/nexus-scratch/svenki17/CMSC818Q"
cd "$REPO"

# Best-effort module loads (cluster-specific; safe if missing).
if command -v module >/dev/null 2>&1; then
  module load cuda/11.3 || true
  module load tensorflow/2.6.0 || true
fi

source .venv_gpu/bin/activate

# Do not upgrade pip here: concurrent Slurm jobs can race and corrupt shared env.
if [[ -f requirements.txt ]]; then
  python -m pip install -q -r requirements.txt regex
else
  python -m pip install -q regex
fi

mkdir -p logs
export HF_HOME="${HF_HOME:-$REPO/.hf}"
