#!/bin/bash
#SBATCH --job-name=run_judge_old_controlled
#SBATCH --output=logs/run_judge_old_controlled_%j.out
#SBATCH --error=logs/run_judge_old_controlled_%j.err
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

exec "${PY}" judge_fintradebench_vertex_claude45.py \
    --input-root "${BASE_DIR}/analysis_results_core403" \
    --output-root "${BASE_DIR}/judge_results_claude45/analysis_results_core403" \
    --models \
        microsoft_phi-4 \
        meta-llama_Llama-3.1-8B-Instruct \
        deepseek-ai_DeepSeek-R1-Distill-Qwen-32B \
        Qwen_Qwen2.5-32B-Instruct \
    --conditions indicator_rag tool_use oracle \
    --max-evidence-chars 70000 \
    --judge-max-tokens 2000 \
    --retry-judge-errors

