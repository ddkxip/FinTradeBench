#!/bin/bash
#SBATCH --job-name=run_judge_ts
#SBATCH --output=logs/run_judge_ts_%j.out
#SBATCH --error=logs/run_judge_ts_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=48:00:00
#SBATCH --partition=normal
#SBATCH --account=ai
#SBATCH --export=ALL

set -euo pipefail

BASE_DIR="${FINTRADEBENCH_ROOT:?Set FINTRADEBENCH_ROOT to the repository/data root}"
RAG_DIR="${BASE_DIR}/rag"
PY="${FINTRADEBENCH_PYTHON:-python}"

CHATTS="${BASE_DIR}/analysis_results_timeseries2026/bytedance-research_ChatTS-8B/native_ts_reasoning__bytedance-research_ChatTS-8B.csv"
TFMGPT="${BASE_DIR}/analysis_results_timeseries2026/gpt-5.4-mini_TimesFM2.5/timesfm25_features__gpt-5.4-mini_TimesFM2.5.csv"

STAGE="${BASE_DIR}/analysis_results_timeseries2026_judge_common"
OUT="${BASE_DIR}/judge_results_claude45/analysis_results_timeseries2026_common"

# HOME is inherited from the execution environment
export CLOUDSDK_CONFIG="${HOME}/.config/gcloud"
export GOOGLE_APPLICATION_CREDENTIALS="${HOME}/.config/gcloud/application_default_credentials.json"
: "${GOOGLE_CLOUD_PROJECT:?Export GOOGLE_CLOUD_PROJECT before running}"
export CLAUDE_VERTEX_REGION="${CLAUDE_VERTEX_REGION:-us-east5}"
export CLAUDE_JUDGE_MODEL="${CLAUDE_JUDGE_MODEL:-claude-sonnet-4-5@20250929}"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1

mkdir -p "${RAG_DIR}/logs"
cd "${RAG_DIR}"

"${PY}" prepare_timeseries_judge_inputs.py \
    --chatts "${CHATTS}" \
    --timesfm-gpt "${TFMGPT}" \
    --output-root "${STAGE}" \
    --expected-common "${EXPECTED_TS_COMMON:-259}"

exec "${PY}" judge_fintradebench_vertex_claude45.py \
    --input-root "${STAGE}" \
    --output-root "${OUT}" \
    --models bytedance-research_ChatTS-8B gpt-5.4-mini_TimesFM2.5 \
    --conditions native_ts_reasoning timesfm25_features \
    --max-evidence-chars 150000 \
    --judge-max-tokens 2000 \
    --retry-judge-errors
