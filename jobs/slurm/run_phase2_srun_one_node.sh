#!/bin/bash
# Example: run Phase 2 on one GPU allocation (non-interactive), scavenger + RTX A6000.
# Replace the inner command with any main.py line from gpu_job_*_phase2.sh.
#
# For an interactive shell on a GPU node (run yourself in ssh):
#   srun --partition=scavenger --account=scavenger --qos=scavenger \
#        --pty --mem=64gb --gres=gpu:rtxa6000:1 bash
#   cd /fs/nexus-scratch/svenki17/CMSC818Q && source .venv_gpu/bin/activate
#   python main.py --dataset longbench --experiment phase2 --max-samples 10 ...

set -euo pipefail
REPO="/fs/nexus-scratch/svenki17/CMSC818Q"

srun --partition=scavenger --account=scavenger --qos=scavenger \
  --mem=64gb --gres=gpu:rtxa6000:1 --time=01:00:00 --ntasks=1 \
  bash -lc "cd '$REPO' && source .venv_gpu/bin/activate && \
  python main.py --dataset longbench --experiment phase2 --max-samples 5 --similarity-threshold 0.35 \
    --embedding-device cuda --phase2-middle-filter surprisal --phase2-lm-device cpu \
    --run-tag srun_smoke_phase2"
