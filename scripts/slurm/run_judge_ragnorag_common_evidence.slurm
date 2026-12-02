#!/bin/bash
#SBATCH --job-name=judge_rr_common
#SBATCH --output=logs/judge_rr_common_%j.out
#SBATCH --error=logs/judge_rr_common_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --partition=normal
#SBATCH --account=ai
#SBATCH --export=ALL

set -euo pipefail
BASE_DIR="${FINTRADEBENCH_ROOT:?Set FINTRADEBENCH_ROOT to the repository/data root}"
RAG_DIR="${BASE_DIR}/rag"
PY="${FINTRADEBENCH_PYTHON:-python}"
SOURCE="${BASE_DIR}/analysis_results_refresh2026_rag_norag"
CANON_ROOT="${BASE_DIR}/analysis_results_core403_refresh2026"
STAGE="${BASE_DIR}/analysis_results_refresh2026_rag_norag_common_judge_evidence"
OUT="${BASE_DIR}/judge_results_claude45/analysis_results_refresh2026_rag_norag_common_evidence"

# HOME is inherited from the execution environment
export CLOUDSDK_CONFIG="${HOME}/.config/gcloud"
export GOOGLE_APPLICATION_CREDENTIALS="${HOME}/.config/gcloud/application_default_credentials.json"
: "${GOOGLE_CLOUD_PROJECT:?Export GOOGLE_CLOUD_PROJECT before running}"
export CLAUDE_VERTEX_REGION="${CLAUDE_VERTEX_REGION:-us-east5}"
export CLAUDE_JUDGE_MODEL="${CLAUDE_JUDGE_MODEL:-claude-sonnet-4-5@20250929}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
mkdir -p "${RAG_DIR}/logs"
cd "${RAG_DIR}"

"${PY}" prepare_common_evidence_ragnorag.py \
  --source-root "${SOURCE}" \
  --canonical-root "${CANON_ROOT}" \
  --output-root "${STAGE}"

exec "${PY}" judge_fintradebench_vertex_claude45_common_evidence.py \
  --input-root "${STAGE}" \
  --output-root "${OUT}" \
  --conditions no_rag rag \
  --max-evidence-chars 70000 \
  --judge-max-tokens 2000 \
  --retry-judge-errors
