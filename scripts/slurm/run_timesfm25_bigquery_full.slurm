#!/bin/bash
#SBATCH --job-name=timesfm25
#SBATCH --output=logs/timesfm25_%j.out
#SBATCH --error=logs/timesfm25_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --partition=normal
#SBATCH --account=ai
#SBATCH --export=ALL

set -euo pipefail

BASE_DIR="${FINTRADEBENCH_ROOT:?Set FINTRADEBENCH_ROOT to the repository/data root}"
RAG_DIR="${BASE_DIR}/rag"
PY="${FINTRADEBENCH_PYTHON:-python}"

# HOME is inherited from the execution environment
export CLOUDSDK_CONFIG="${HOME}/.config/gcloud"
export GOOGLE_APPLICATION_CREDENTIALS="${HOME}/.config/gcloud/application_default_credentials.json"
: "${GOOGLE_CLOUD_PROJECT:?Export GOOGLE_CLOUD_PROJECT before running}"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

mkdir -p "${RAG_DIR}/logs"
cd "${RAG_DIR}"

"${PY}" prepare_timesfm25_bigquery.py \
    --questions "${BASE_DIR}/Questions/FinTradeBench_Core_Clean_403.csv" \
    --combined-dir "${BASE_DIR}/output/combined" \
    --output-dir "${BASE_DIR}/analysis_results_timeseries2026/timesfm25" \
    --project-id "${GOOGLE_CLOUD_PROJECT}" \
    --dataset "fintradebench_ts" \
    --history-table "timesfm25_history" \
    --forecast-table "timesfm25_forecast" \
    --history-points 128 \
    --min-points 3 \
    --horizon 5

echo "TimesFM full feature generation complete."
