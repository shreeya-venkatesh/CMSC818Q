#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
JOBS_DIR="$REPO_ROOT/jobs/slurm"
cd "$REPO_ROOT" || exit 1
mkdir -p logs
H1=$(sbatch --export=ALL --parsable "$JOBS_DIR/gpu_job_hotpotqa_phase2.sh")
H2=$(sbatch --export=ALL --parsable "$JOBS_DIR/gpu_job_judge_hotpotqa_phase2.sh")
I1=$(sbatch --export=ALL --parsable "$JOBS_DIR/gpu_job_infinitebench_phase2.sh")
I2=$(sbatch --export=ALL --parsable "$JOBS_DIR/gpu_job_judge_infinitebench_phase2.sh")
Z1=$(sbatch --export=ALL --parsable "$JOBS_DIR/gpu_job_zero_scrolls_phase2.sh")
Z2=$(sbatch --export=ALL --parsable "$JOBS_DIR/gpu_job_judge_zero_scrolls_phase2.sh")
Q1=$(sbatch --export=ALL --parsable "$JOBS_DIR/gpu_job_qasper_phase2.sh")
Q2=$(sbatch --export=ALL --parsable "$JOBS_DIR/gpu_job_judge_qasper_phase2.sh")
echo "$H1 $H2 $I1 $I2 $Z1 $Z2 $Q1 $Q2"
