#!/bin/bash
#SBATCH --job-name=chatts8b_ftb
#SBATCH --output=logs/chatts8b_ftb_%j.out
#SBATCH --error=logs/chatts8b_ftb_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --time=2:00:00
#SBATCH --partition=highgpu
#SBATCH --export=ALL
#SBATCH --account=ai

set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
module load cuda

BASE_DIR="${FINTRADEBENCH_ROOT:?Set FINTRADEBENCH_ROOT to the repository/data root}"
RAG_DIR="${BASE_DIR}/rag"
PY="${FINTRADEBENCH_PYTHON:-python}"
QUESTIONS="${BASE_DIR}/Questions/FinTradeBench_Core_Clean_403.csv"
MODEL="bytedance-research/ChatTS-8B"

# HOME is inherited from the execution environment
export HF_HOME="${HOME}/.cache/huggingface"
export HF_HUB_CACHE="${HOME}/.cache/hub"
export TRANSFORMERS_CACHE="${HOME}/.cache/transformers"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

mkdir -p "${RAG_DIR}/logs"
cd "${RAG_DIR}"

nvidia-smi

exec "${PY}" run_chatts8b_fintradebench.py \
    --model "${MODEL}" \
    --questions "${QUESTIONS}" \
    --combined-dir "${BASE_DIR}/output/combined" \
    --rag-store "${BASE_DIR}/rag_store_slurm" \
    --output-dir "${BASE_DIR}/analysis_results_timeseries2026/bytedance-research_ChatTS-8B" \
    --global-cutoff "2025-09-30" \
    --undated-policy global_cutoff \
    --lanes Trading Hybrid \
    --history-points 128 \
    --min-series-points 64 \
    --max-series-per-prompt 25 \
    --max-new-tokens 2000 \
    --chunk-max-new-tokens 600 \
    --retrieval-device cpu \
    --retry-failed-only
