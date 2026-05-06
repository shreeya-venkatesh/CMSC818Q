#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMMON="$REPO_ROOT/jobs/slurm/gpu_job_common.inc.sh"

cd "$REPO_ROOT"
mkdir -p logs

DROP_MIN="${RANDOM_BASELINE_DROP_MIN:-0.85}"
DROP_MAX="${RANDOM_BASELINE_DROP_MAX:-0.90}"
TAG="${RANDOM_BASELINE_TAG:-random85_90}"
GEN_MODEL="${RANDOM_BASELINE_GEN_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"

submit_job() {
  local name="$1"
  local logfile="$2"
  local cmd="$3"
  sbatch --export=ALL --parsable \
    --job-name="$name" \
    --output="$logfile" \
    --error="$logfile" \
    --ntasks=1 \
    --cpus-per-task=4 \
    --gres=gpu:rtxa4000:1 \
    --time=24:00:00 \
    --partition=scavenger \
    --account=scavenger \
    --qos=scavenger \
    --chdir="$REPO_ROOT" \
    --wrap "source \"$COMMON\" && $cmd"
}

L_EMBED=$(submit_job "longb_rnd" "logs/longbench_random85_90-%j.log" \
  "python main.py --dataset longbench --experiment random --max-samples ${RANDOM_BASELINE_LONGBENCH:--1} --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --run-tag $TAG")
L_JUDGE=$(submit_job "longb_rndj" "logs/longbench_random85_90_judge-%j.log" \
  "python main.py --dataset longbench --experiment random --max-samples ${RANDOM_BASELINE_LONGBENCH:--1} --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --use-llm-judge --gen-model $GEN_MODEL --run-tag ${TAG}_judge")

U_EMBED=$(submit_job "ultra_rnd" "logs/ultrachat_random85_90-%j.log" \
  "python main.py --dataset ultrachat --experiment random --max-samples ${RANDOM_BASELINE_ULTRACHAT:--1} --split train_sft --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --run-tag $TAG")
U_JUDGE=$(submit_job "ultra_rndj" "logs/ultrachat_random85_90_judge-%j.log" \
  "python main.py --dataset ultrachat --experiment random --max-samples ${RANDOM_BASELINE_ULTRACHAT:--1} --split train_sft --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --use-llm-judge --gen-model $GEN_MODEL --run-tag ${TAG}_judge")

N_EMBED=$(submit_job "narqa_rnd" "logs/narrativeqa_random85_90-%j.log" \
  "python main.py --dataset narrativeqa --experiment random --max-samples ${RANDOM_BASELINE_NARRATIVEQA:--1} --split test --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --run-tag $TAG")
N_JUDGE=$(submit_job "narqa_rndj" "logs/narrativeqa_random85_90_judge-%j.log" \
  "python main.py --dataset narrativeqa --experiment random --max-samples ${RANDOM_BASELINE_NARRATIVEQA:--1} --split test --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --use-llm-judge --gen-model $GEN_MODEL --run-tag ${TAG}_judge")

G_MC=$(submit_job "gpqa_rnd" "logs/gpqa_random85_90-%j.log" \
  "python main.py --dataset gpqa --experiment random --max-samples ${RANDOM_BASELINE_GPQA:--1} --split test --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --run-tag $TAG")

M_MC=$(submit_job "mmlu_rnd" "logs/mmlu_random85_90-%j.log" \
  "python main.py --dataset mmlu --experiment random --max-samples ${RANDOM_BASELINE_MMLU:--1} --split test --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --run-tag $TAG")

echo "$L_EMBED $L_JUDGE $U_EMBED $U_JUDGE $N_EMBED $N_JUDGE $G_MC $M_MC"
