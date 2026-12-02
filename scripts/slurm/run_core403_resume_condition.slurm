#!/bin/bash
#SBATCH --job-name=ftb403_resume
#SBATCH --output=logs/core403_resume_%j.out
#SBATCH --error=logs/core403_resume_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --partition=highgpu
#SBATCH --export=ALL
#SBATCH --account=ai

set -euo pipefail
module load cuda

BASE_DIR="${FINTRADEBENCH_ROOT:?Set FINTRADEBENCH_ROOT to the repository/data root}"
RAG_DIR="${BASE_DIR}/rag"
PYTHON_BIN="${FINTRADEBENCH_PYTHON:-python}"

MODEL="${1:?First argument must be Hugging Face model ID}"
CONDITION="${2:?Second argument must be indicator_rag, tool_use, or oracle}"

case "${CONDITION}" in
    indicator_rag|tool_use|oracle) ;;
    *) echo "ERROR: unsupported condition: ${CONDITION}"; exit 1 ;;
esac

export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_TOKEN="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"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "ERROR: HF_TOKEN is not exported."
    exit 1
fi

GLOBAL_CUTOFF="${FINTRADEBENCH_GLOBAL_CUTOFF:-2025-09-30}"
SAFE_MODEL=$(echo "${MODEL}" | sed 's#[/: ]#_#g')

QUESTIONS="${BASE_DIR}/Questions/FinTradeBench_Core_Clean_403.csv"
OUTPUT_DIR="${BASE_DIR}/analysis_results_core403/${SAFE_MODEL}"

mkdir -p "${RAG_DIR}/logs"
mkdir -p "${OUTPUT_DIR}"
cd "${RAG_DIR}"

echo "============================================================================"
echo "FinTradeBench Core-403 RESUME"
echo "Model:       ${MODEL}"
echo "Condition:   ${CONDITION}"
echo "Questions:   ${QUESTIONS}"
echo "Output:      ${OUTPUT_DIR}"
echo "============================================================================"

# IMPORTANT:
# Do NOT use --retry-failed-only here.
# The output CSV has already been seeded with reusable successful rows.
# v4.1 load_processed_keys() will skip those and generate only missing rows.

exec "${PYTHON_BIN}" fintradebench_core_conditions_v4_1_retry.py \
    --model "${MODEL}" \
    --conditions "${CONDITION}" \
    --base-dir "${BASE_DIR}" \
    --questions "${QUESTIONS}" \
    --combined-dir "${BASE_DIR}/output/combined" \
    --rag-store "${BASE_DIR}/rag_store_slurm" \
    --output-dir "${OUTPUT_DIR}" \
    --global-cutoff "${GLOBAL_CUTOFF}" \
    --undated-policy global_cutoff \
    --load-in-4bit \
    --max-new-tokens 1200 \
    --max-indicator-context-chars 90000 \
    --save-context
