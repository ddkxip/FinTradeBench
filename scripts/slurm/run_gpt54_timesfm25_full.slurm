#!/bin/bash
#SBATCH --job-name=gpt_timesfm
#SBATCH --output=logs/gpt_timesfm_%j.out
#SBATCH --error=logs/gpt_timesfm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=18:00:00
#SBATCH --partition=normal
#SBATCH --account=ai
#SBATCH --export=ALL

set -euo pipefail

BASE_DIR="${FINTRADEBENCH_ROOT:?Set FINTRADEBENCH_ROOT to the repository/data root}"
RAG_DIR="${BASE_DIR}/rag"
PY="${FINTRADEBENCH_PYTHON:-python}"

: "${AZURE_OPENAI_BASE_URL:?Export AZURE_OPENAI_BASE_URL}"
: "${AZURE_OPENAI_API_KEY:?Export AZURE_OPENAI_API_KEY}"

# HOME is inherited from the execution environment
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

mkdir -p "${RAG_DIR}/logs"
cd "${RAG_DIR}"

exec "${PY}" run_gpt54_timesfm25_features.py \
    --questions "${BASE_DIR}/Questions/FinTradeBench_Core_Clean_403.csv" \
    --combined-dir "${BASE_DIR}/output/combined" \
    --rag-store "${BASE_DIR}/rag_store_slurm" \
    --features "${BASE_DIR}/analysis_results_timeseries2026/timesfm25/timesfm25_features.csv" \
    --output-dir "${BASE_DIR}/analysis_results_timeseries2026/gpt-5.4-mini_TimesFM2.5" \
    --global-cutoff "2025-09-30" \
    --deployment "${AZURE_GPT54_DEPLOYMENT:-ftb-gpt54mini}" \
    --max-new-tokens 3000 \
    --retrieval-device cpu \
    --retry-failed-only
