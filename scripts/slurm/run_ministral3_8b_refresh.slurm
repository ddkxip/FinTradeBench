#!/bin/bash
#SBATCH --job-name=ftb_ministral
#SBATCH --output=logs/ftb_ministral_%j.out
#SBATCH --error=logs/ftb_ministral_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --time=18:00:00
#SBATCH --partition=highgpu
#SBATCH --export=ALL
#SBATCH --account=ai
set -euo pipefail
module load cuda

BASE_DIR="${FINTRADEBENCH_ROOT:?Set FINTRADEBENCH_ROOT to the repository/data root}"
RAG_DIR="${BASE_DIR}/rag"
QUESTIONS="${BASE_DIR}/Questions/FinTradeBench_Core_Clean_403.csv"
PYTHON_BIN="${FINTRADEBENCH_PYTHON:-python}"
VLLM_BIN="${FINTRADEBENCH_VLLM:-vllm}"


PYTHON_BIN="${FINTRADEBENCH_PYTHON:-python}"
VLLM_BIN="${FINTRADEBENCH_VLLM:-vllm}"
MODEL="mistralai/Ministral-3-8B-Instruct-2512"
PORT=$((18000 + SLURM_JOB_ID % 1000))
API_BASE="http://127.0.0.1:${PORT}/v1"
GLOBAL_CUTOFF="${FINTRADEBENCH_GLOBAL_CUTOFF:-2025-09-30}"
SAFE_MODEL=$(echo "${MODEL}" | sed 's#[/: ]#_#g')

export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "ERROR: HF_TOKEN is not exported."
    exit 1
fi

mkdir -p "${RAG_DIR}/logs"
cd "${RAG_DIR}"

SERVER_LOG="logs/vllm_${SAFE_MODEL}_${SLURM_JOB_ID}.log"

cleanup() {
    if [[ -n "${SERVER_PID:-}" ]]; then
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

echo "============================================================================"
echo "FinTradeBench 2026 refresh"
echo "Model:       ${MODEL}"
echo "GPUs:        1 x H100 80GB"
echo "Node:        $(hostname)"
echo "API port:    ${PORT}"
echo "Questions:   ${QUESTIONS}"
echo "============================================================================"
echo "Python: $(command -v python)"
echo "vLLM:   $(command -v vllm)"
echo "Ninja:  $(command -v ninja)"
echo "NVCC:   $(command -v nvcc)"
ninja --version
echo "[SERVER] Starting vLLM..."
"${VLLM_BIN}" serve "${MODEL}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --served-model-name "${MODEL}" \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --tokenizer-mode mistral --config-format mistral --load-format mistral --trust-remote-code \
    > "${SERVER_LOG}" 2>&1 &

SERVER_PID=$!

echo "[SERVER] PID=${SERVER_PID}; waiting for health endpoint..."
READY=0
for i in $(seq 1 180); do
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        READY=1
        break
    fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "ERROR: vLLM server exited early."
        tail -n 150 "${SERVER_LOG}" || true
        exit 1
    fi
    sleep 5
done

if [[ "${READY}" -ne 1 ]]; then
    echo "ERROR: vLLM server did not become ready."
    tail -n 150 "${SERVER_LOG}" || true
    exit 1
fi

echo "[SERVER] Ready."

#echo "[RUN] Historical-budget No-RAG + RAG refresh"
#"${PYTHON_BIN}" fintradebench_refresh_rag_norag_vllm.py \
#    --model "${MODEL}" \
#    --modes no_rag rag \
#    --base-dir "${BASE_DIR}" \
#    --questions "${QUESTIONS}" \
#    --combined-dir "${BASE_DIR}/output/combined" \
#    --rag-store "${BASE_DIR}/rag_store_slurm" \
#    --output-dir "${BASE_DIR}/analysis_results_refresh2026_rag_norag/${SAFE_MODEL}" \
#    --global-cutoff "${GLOBAL_CUTOFF}" \
#    --undated-policy global_cutoff \
#    --retrieval-device cpu \
#    --api-base "${API_BASE}" \
#    --api-key EMPTY \
#    --max-new-tokens 1200 \
#    --temperature 0.1 \
#    --top-p 0.9 \
#    --save-context
echo "[RUN] Controlled conditions"

"${PYTHON_BIN}" fintradebench_core_conditions_vllm.py \
    --model "${MODEL}" \
    --conditions indicator_rag tool_use oracle \
    --base-dir "${BASE_DIR}" \
    --questions "${QUESTIONS}" \
    --combined-dir "${BASE_DIR}/output/combined" \
    --rag-store "${BASE_DIR}/rag_store_slurm" \
    --output-dir "${BASE_DIR}/analysis_results_core403_refresh2026/${SAFE_MODEL}" \
    --global-cutoff "${GLOBAL_CUTOFF}" \
    --undated-policy global_cutoff \
    --retrieval-device cpu \
    --api-base "${API_BASE}" \
    --api-key EMPTY \
    --max-new-tokens 1200 \
    --max-indicator-context-chars 90000 \
    --save-context \
    --disable-thinking
echo ""
echo "============================================================================"
echo "REFRESH JOB COMPLETE: $(date)"
echo "============================================================================"
