#!/bin/bash
#SBATCH --job-name=ib_p2j
#SBATCH --output=logs/judge_infinitebench_phase2-%j.log
#SBATCH --error=logs/judge_infinitebench_phase2-%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --time=24:00:00
#SBATCH --partition=scavenger
#SBATCH --account=scavenger
#SBATCH --qos=scavenger
#SBATCH --chdir=/fs/nexus-scratch/svenki17/CMSC818Q
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
_COMMON="${SCRIPT_DIR}/gpu_job_common.inc.sh"
[[ -f "$_COMMON" ]] || _COMMON="/fs/nexus-scratch/svenki17/CMSC818Q/jobs/slurm/gpu_job_common.inc.sh"
set -euo pipefail
source "$_COMMON"
MAX="${PHASE2_INFINITEBENCH_JUDGE:--1}"
python main.py --dataset infinitebench_math_find --experiment phase2 --max-samples "$MAX" --similarity-threshold 0.35 --max-chars 200000 --embedding-device cuda --phase2-middle-filter surprisal --phase2-lm-device cpu --use-llm-judge --llm-provider local-hf --gen-model Qwen/Qwen2.5-0.5B-Instruct --judge-model Qwen/Qwen2.5-0.5B-Instruct --split all --run-tag gpu_phase2_judge
python main.py --dataset infinitebench_code_debug --experiment phase2 --max-samples "$MAX" --similarity-threshold 0.35 --max-chars 500000 --embedding-device cuda --phase2-middle-filter surprisal --phase2-lm-device cpu --use-llm-judge --llm-provider local-hf --gen-model Qwen/Qwen2.5-0.5B-Instruct --judge-model Qwen/Qwen2.5-0.5B-Instruct --split all --run-tag gpu_phase2_judge
