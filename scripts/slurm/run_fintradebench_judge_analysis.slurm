#!/bin/bash
#SBATCH --job-name=ftb_analysis
#SBATCH --output=logs/ftb_analysis_%j.out
#SBATCH --error=logs/ftb_analysis_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --partition=normal
#SBATCH --account=ai

set -euo pipefail

BASE_DIR="${FINTRADEBENCH_ROOT:?Set FINTRADEBENCH_ROOT to the repository/data root}"
RAG_DIR="${BASE_DIR}/rag"
PY="${FINTRADEBENCH_PYTHON:-python}"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

mkdir -p "${RAG_DIR}/logs"
cd "${RAG_DIR}"

exec "${PY}" analyze_fintradebench_judges.py \
    --base-dir "${BASE_DIR}" \
    --output-dir "${BASE_DIR}/final_analysis_2026/judge_analysis" \
    --bootstrap-n 5000 \
    --seed 42
