#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

POLICY_MODEL="${POLICY_MODEL:-/home/Administrator/models/Qwen2.5-VL-7B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen2.5-VL-7B-Instruct}"
MIND2WEB_DATA="${MIND2WEB_DATA:-/home/Administrator/.cache/Mind2Web_ms}"
INDEX_PARQUET="${INDEX_PARQUET:-data/mind2web_evolvingrl_style/test.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-results/mind2web_qwen25vl7b_evolvingrl_style}"
POLICY_PORT="${POLICY_PORT:-8000}"
POLICY_GPUS="${POLICY_GPUS:-0,1,2,3}"
POLICY_TP="${POLICY_TP:-4}"
POLICY_GPU_MEM="${POLICY_GPU_MEM:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
READY_RETRIES="${READY_RETRIES:-180}"
READY_INTERVAL="${READY_INTERVAL:-2}"
TEMPERATURE="${TEMPERATURE:-0.0}"
MAX_TOKENS="${MAX_TOKENS:-256}"
TIMEOUT="${TIMEOUT:-120}"
HISTORY_LENGTH="${HISTORY_LENGTH:-4}"
LIMIT="${LIMIT:-}"
START_INDEX="${START_INDEX:-0}"

if [[ "${INDEX_PARQUET}" = /* ]]; then
    INDEX_PARQUET_PATH="${INDEX_PARQUET}"
else
    INDEX_PARQUET_PATH="${REPO_ROOT}/${INDEX_PARQUET}"
fi

if [[ "${OUTPUT_DIR}" = /* ]]; then
    OUTPUT_DIR_PATH="${OUTPUT_DIR}"
else
    OUTPUT_DIR_PATH="${REPO_ROOT}/${OUTPUT_DIR}"
fi

set +u
if [[ -f /home/Administrator/miniconda3/etc/profile.d/conda.sh ]]; then
    source /home/Administrator/miniconda3/etc/profile.d/conda.sh
    conda activate MemCompiler
fi
set -u

export TRANSFORMERS_OFFLINE=1

if [[ ! -f "${INDEX_PARQUET_PATH}" ]]; then
    echo "[eval] ERROR: index parquet not found: ${INDEX_PARQUET_PATH}" >&2
    echo "[eval] Please run scripts/prepare_mind2web_parquet.py first." >&2
    exit 1
fi

cleanup() {
    echo "[cleanup] stopping vLLM server..."
    kill "${POLICY_PID:-}" 2>/dev/null || true
    wait "${POLICY_PID:-}" 2>/dev/null || true
    echo "[cleanup] done."
}
trap cleanup EXIT

echo "[vllm] starting policy server on port ${POLICY_PORT} using GPUs ${POLICY_GPUS} (TP=${POLICY_TP})..."
CUDA_VISIBLE_DEVICES="${POLICY_GPUS}" vllm serve "${POLICY_MODEL}" \
    --port "${POLICY_PORT}" \
    --tensor-parallel-size "${POLICY_TP}" \
    --gpu-memory-utilization "${POLICY_GPU_MEM}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --served-model-name "${SERVED_MODEL_NAME}" &
POLICY_PID=$!

echo "[vllm] waiting for server..."
SERVER_READY=0
for _ in $(seq 1 "${READY_RETRIES}"); do
    if curl -s "http://localhost:${POLICY_PORT}/health" >/dev/null 2>&1; then
        echo "[vllm] server ready."
        SERVER_READY=1
        break
    fi
    sleep "${READY_INTERVAL}"
done

if [[ "${SERVER_READY}" -ne 1 ]]; then
    echo "[vllm] ERROR: server did not become ready within timeout." >&2
    echo "[vllm] health endpoint: http://localhost:${POLICY_PORT}/health" >&2
    exit 1
fi

EVAL_ARGS=(
    --mind2web-data "${MIND2WEB_DATA}"
    --index-parquet "${INDEX_PARQUET_PATH}"
    --api-base "http://localhost:${POLICY_PORT}/v1"
    --model-name "${SERVED_MODEL_NAME}"
    --tokenizer-path "${POLICY_MODEL}"
    --output-dir "${OUTPUT_DIR_PATH}"
    --history-length "${HISTORY_LENGTH}"
    --start-index "${START_INDEX}"
    --temperature "${TEMPERATURE}"
    --max-tokens "${MAX_TOKENS}"
    --timeout "${TIMEOUT}"
)

if [[ -n "${LIMIT}" ]]; then
    EVAL_ARGS+=(--limit "${LIMIT}")
fi

echo "[eval] running Mind2Web replay evaluation..."
python "${REPO_ROOT}/scripts/evaluate_qwen_mind2web.py" "${EVAL_ARGS[@]}"
echo "[eval] done."
