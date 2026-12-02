#!/bin/bash
#SBATCH --job-name=gpt54_ctrl
#SBATCH --output=logs/gpt54_ctrl_%j.out
#SBATCH --error=logs/gpt54_ctrl_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --partition=normal
#SBATCH --export=ALL
#SBATCH --account=ai

set -euo pipefail

BASE_DIR="${FINTRADEBENCH_ROOT:?Set FINTRADEBENCH_ROOT to the repository/data root}"
RAG_DIR="${BASE_DIR}/rag"
PYTHON_BIN="${FINTRADEBENCH_PYTHON:-python}"
QUESTIONS="${BASE_DIR}/Questions/FinTradeBench_Core_Clean_403.csv"
GLOBAL_CUTOFF="${FINTRADEBENCH_GLOBAL_CUTOFF:-2025-09-30}"
DEPLOYMENT="${AZURE_GPT54_DEPLOYMENT:-ftb-gpt54mini}"

: "${AZURE_OPENAI_BASE_URL:?Export AZURE_OPENAI_BASE_URL before sbatch}"
: "${AZURE_OPENAI_API_KEY:?Export AZURE_OPENAI_API_KEY before sbatch}"

# HOME is inherited from the execution environment
export XDG_CACHE_HOME="${HOME}/.cache"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export PYTHONUNBUFFERED=1

mkdir -p "${RAG_DIR}/logs"
cd "${RAG_DIR}"

echo "============================================================================"
echo "FinTradeBench GPT-5.4-mini controlled conditions"
echo "Node:       $(hostname)"
echo "Deployment: ${DEPLOYMENT}"
echo "Conditions: indicator_rag tool_use oracle"
echo "Questions:  ${QUESTIONS}"
echo "============================================================================"

exec "${PYTHON_BIN}" fintradebench_core_conditions_azure_gpt.py \
    --model "gpt-5.4-mini" \
    --deployment "${DEPLOYMENT}" \
    --conditions indicator_rag tool_use oracle \
    --base-dir "${BASE_DIR}" \
    --questions "${QUESTIONS}" \
    --combined-dir "${BASE_DIR}/output/combined" \
    --rag-store "${BASE_DIR}/rag_store_slurm" \
    --output-dir "${BASE_DIR}/analysis_results_core403_refresh2026/gpt-5.4-mini" \
    --global-cutoff "${GLOBAL_CUTOFF}" \
    --undated-policy global_cutoff \
    --retrieval-device cpu \
    --reasoning-effort none \
    --max-new-tokens 3000 \
    --router-max-new-tokens 120 \
    --max-indicator-context-chars 90000 \
    --max-tool-context-chars 40000 \
    --max-oracle-context-chars 45000 \
    --max-total-context-chars 70000 \
    --retry-failed-only \
    --save-context
