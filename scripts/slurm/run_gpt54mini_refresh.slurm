#!/bin/bash
#SBATCH --job-name=gpt54mini_refresh
#SBATCH --output=logs/gpt54mini_refresh_%j.out
#SBATCH --error=logs/gpt54mini_refresh_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --partition=normal
#SBATCH --export=ALL
#SBATCH --account=ai

set -euo pipefail

BASE_DIR="${FINTRADEBENCH_ROOT:?Set FINTRADEBENCH_ROOT to the repository/data root}"
RAG_DIR="${BASE_DIR}/rag"
PYTHON_BIN="${FINTRADEBENCH_PYTHON:-python}"
QUESTIONS="${BASE_DIR}/Questions/FinTradeBench_Core_Clean_403.csv"
GLOBAL_CUTOFF="${FINTRADEBENCH_GLOBAL_CUTOFF:-2025-09-30}"
MODEL="gpt-5.4-mini"
SAFE_MODEL=$(echo "${MODEL}" | sed 's#[/: ]#_#g')

# HOME is inherited from the execution environment
export XDG_CACHE_HOME="${HOME}/.cache"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export PYTHONUNBUFFERED=1

mkdir -p "${RAG_DIR}/logs"
cd "${RAG_DIR}"

echo "Provider: azure_gpt"
echo "Model:    ${MODEL}"
echo "Node:     $(hostname)"

exec "${PYTHON_BIN}" fintradebench_refresh_rag_norag_cloud.py \
    --provider "azure_gpt" \
    --model "${MODEL}" \
    --modes no_rag rag \
    --base-dir "${BASE_DIR}" \
    --questions "${QUESTIONS}" \
    --combined-dir "${BASE_DIR}/output/combined" \
    --rag-store "${BASE_DIR}/rag_store_slurm" \
    --output-dir "${BASE_DIR}/analysis_results_refresh2026_rag_norag/${SAFE_MODEL}" \
    --global-cutoff "${GLOBAL_CUTOFF}" \
    --undated-policy global_cutoff \
    --retrieval-device cpu \
    --max-new-tokens 10000 \
    --save-context \
    --deployment "${AZURE_GPT54_DEPLOYMENT:?Export AZURE_GPT54_DEPLOYMENT}" \
    --azure-base-url "${AZURE_OPENAI_BASE_URL:?Export AZURE_OPENAI_BASE_URL}" \
    --azure-api-key "${AZURE_OPENAI_API_KEY:?Export AZURE_OPENAI_API_KEY}" \
    --reasoning-effort none
