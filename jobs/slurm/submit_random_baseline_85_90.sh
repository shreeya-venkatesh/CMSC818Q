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

H_EMBED=$(submit_job "hotpot_rnd" "logs/hotpotqa_random85_90-%j.log" \
  "python main.py --dataset hotpotqa --experiment random --max-samples ${RANDOM_BASELINE_HOTPOTQA:-5000} --split all --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --run-tag $TAG")
H_JUDGE=$(submit_job "hotpot_rndj" "logs/hotpotqa_random85_90_judge-%j.log" \
  "python main.py --dataset hotpotqa --experiment random --max-samples ${RANDOM_BASELINE_HOTPOTQA:-5000} --split all --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --use-llm-judge --gen-model $GEN_MODEL --run-tag ${TAG}_judge")

Q_EMBED=$(submit_job "qasper_rnd" "logs/qasper_random85_90-%j.log" \
  "python main.py --dataset qasper --experiment random --max-samples ${RANDOM_BASELINE_QASPER:-1000} --split all --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --run-tag $TAG")
Q_JUDGE=$(submit_job "qasper_rndj" "logs/qasper_random85_90_judge-%j.log" \
  "python main.py --dataset qasper --experiment random --max-samples ${RANDOM_BASELINE_QASPER:-1000} --split all --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --use-llm-judge --gen-model $GEN_MODEL --run-tag ${TAG}_judge")

Z_EMBED=$(submit_job "govrep_rnd" "logs/govreport_random85_90-%j.log" \
  "python main.py --dataset zero_scrolls_govreport --experiment random --max-samples ${RANDOM_BASELINE_GOVREPORT:-2000} --split all --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --run-tag $TAG")
Z_JUDGE=$(submit_job "govrep_rndj" "logs/govreport_random85_90_judge-%j.log" \
  "python main.py --dataset zero_scrolls_govreport --experiment random --max-samples ${RANDOM_BASELINE_GOVREPORT:-2000} --split all --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --use-llm-judge --gen-model $GEN_MODEL --run-tag ${TAG}_judge")

G_DET=$(submit_job "gsm8k_rnd" "logs/gsm8k_random85_90-%j.log" \
  "python main.py --dataset gsm8k --experiment random --max-samples ${RANDOM_BASELINE_GSM8K:-2000} --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --record-inference-latency --gen-model $GEN_MODEL --run-tag ${TAG}_det")

I_MATH=$(submit_job "ib_math_rnd" "logs/infinitebench_math_find_random85_90-%j.log" \
  "python main.py --dataset infinitebench_math_find --experiment random --max-samples ${RANDOM_BASELINE_INFINITEBENCH_MATH:-2000} --split all --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --record-inference-latency --gen-model $GEN_MODEL --run-tag ${TAG}_det")
I_CODE=$(submit_job "ib_code_rnd" "logs/infinitebench_code_debug_random85_90-%j.log" \
  "python main.py --dataset infinitebench_code_debug --experiment random --max-samples ${RANDOM_BASELINE_INFINITEBENCH_CODE:-2000} --split all --similarity-threshold 0.35 --embedding-device cuda --random-drop-min $DROP_MIN --random-drop-max $DROP_MAX --run-tag $TAG")

echo "$H_EMBED $H_JUDGE $Q_EMBED $Q_JUDGE $Z_EMBED $Z_JUDGE $G_DET $I_MATH $I_CODE"
