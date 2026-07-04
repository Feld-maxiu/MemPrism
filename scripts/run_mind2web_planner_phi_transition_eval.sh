#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

function resolve_path() {
    local value="$1"
    if [[ "${value}" = /* ]]; then
        printf '%s' "${value}"
    else
        printf '%s/%s' "${REPO_ROOT}" "${value}"
    fi
}

PLANNER_CKPT="${PLANNER_CKPT:-checkpoints/planner_mind2web_phi_tau2_then_tau0_calib_lr2e6/d1_epoch_1.pt}"
MIND2WEB_DATA="${MIND2WEB_DATA:-/home/Administrator/.cache/Mind2Web_ms}"
INDEX_PARQUET="${INDEX_PARQUET:-data/mind2web_evolvingrl_style/test.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-results/mind2web_planner_phi_transition_eval}"
SAVE_VIEW_DIR="${SAVE_VIEW_DIR:-${OUTPUT_DIR}/views}"

POLICY_MODEL="${POLICY_MODEL:-/home/Administrator/models/Qwen2.5-VL-7B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "${POLICY_MODEL}")}"
POLICY_PORT="${POLICY_PORT:-8000}"
POLICY_GPUS="${POLICY_GPUS:-0,1,2,3}"
POLICY_TP="${POLICY_TP:-4}"
POLICY_GPU_MEM="${POLICY_GPU_MEM:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
READY_RETRIES="${READY_RETRIES:-180}"
READY_INTERVAL="${READY_INTERVAL:-2}"

TEMPERATURE="${TEMPERATURE:-0.0}"
MAX_TOKENS="${MAX_TOKENS:-512}"
MAX_CONTEXT_LENGTH="${MAX_CONTEXT_LENGTH:-32768}"
TIMEOUT="${TIMEOUT:-120}"
PLANNER_DEVICE="${PLANNER_DEVICE:-cuda}"
RECENT_TRACE_STEPS="${RECENT_TRACE_STEPS:-2}"
WINDOW_SUMMARY_CHANNEL="${WINDOW_SUMMARY_CHANNEL:-action_frequency}"
LIMIT="${LIMIT:-100}"
START_INDEX="${START_INDEX:-0}"
VLM_IMAGE_MAX_SIDE="${VLM_IMAGE_MAX_SIDE:-672}"
SAVE_VIEW_EVERY="${SAVE_VIEW_EVERY:-1}"
PHI_TIMEOUT="${PHI_TIMEOUT:-300}"
PHI_BACKEND="${PHI_BACKEND:-vllm}"
PHI_MODEL_NAME="${PHI_MODEL_NAME:-${SERVED_MODEL_NAME}}"

PLANNER_CKPT_PATH="$(resolve_path "${PLANNER_CKPT}")"
INDEX_PARQUET_PATH="$(resolve_path "${INDEX_PARQUET}")"
OUTPUT_DIR_PATH="$(resolve_path "${OUTPUT_DIR}")"
SAVE_VIEW_DIR_PATH="$(resolve_path "${SAVE_VIEW_DIR}")"
MIND2WEB_DATA_PATH="$(resolve_path "${MIND2WEB_DATA}")"
POLICY_MODEL_PATH="$(resolve_path "${POLICY_MODEL}")"

set +u
if [[ -f /home/Administrator/miniconda3/etc/profile.d/conda.sh ]]; then
    source /home/Administrator/miniconda3/etc/profile.d/conda.sh
    conda activate MemCompiler
fi
set -u

export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HOME="${HF_HOME:-/home/Administrator/models}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/Administrator/models}"

if [[ ! -f "${PLANNER_CKPT_PATH}" ]]; then
    echo "[eval] ERROR: planner checkpoint not found: ${PLANNER_CKPT_PATH}" >&2
    exit 1
fi

if [[ ! -f "${INDEX_PARQUET_PATH}" ]]; then
    echo "[eval] ERROR: index parquet not found: ${INDEX_PARQUET_PATH}" >&2
    exit 1
fi

if [[ ! -d "${MIND2WEB_DATA_PATH}" ]]; then
    echo "[eval] ERROR: Mind2Web data root not found: ${MIND2WEB_DATA_PATH}" >&2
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
CUDA_VISIBLE_DEVICES="${POLICY_GPUS}" vllm serve "${POLICY_MODEL_PATH}" \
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
    --mind2web-data "${MIND2WEB_DATA_PATH}"
    --index-parquet "${INDEX_PARQUET_PATH}"
    --planner-checkpoint "${PLANNER_CKPT_PATH}"
    --api-base "http://localhost:${POLICY_PORT}/v1"
    --model-name "${SERVED_MODEL_NAME}"
    --tokenizer-path "${POLICY_MODEL_PATH}"
    --phi-backend "${PHI_BACKEND}"
    --phi-api-base "http://localhost:${POLICY_PORT}/v1"
    --phi-model-name "${PHI_MODEL_NAME}"
    --recent-trace-steps "${RECENT_TRACE_STEPS}"
    --window-summary-channel "${WINDOW_SUMMARY_CHANNEL}"
    --save-view-dir "${SAVE_VIEW_DIR_PATH}"
    --output-dir "${OUTPUT_DIR_PATH}"
    --planner-device "${PLANNER_DEVICE}"
    --limit "${LIMIT}"
    --start-index "${START_INDEX}"
    --temperature "${TEMPERATURE}"
    --max-tokens "${MAX_TOKENS}"
    --max-context-length "${MAX_CONTEXT_LENGTH}"
    --timeout "${TIMEOUT}"
    --phi-timeout "${PHI_TIMEOUT}"
    --vlm-image-max-side "${VLM_IMAGE_MAX_SIDE}"
    --save-view-every "${SAVE_VIEW_EVERY}"
)

echo "[eval] running Mind2Web planner evaluation..."
python "${REPO_ROOT}/scripts/evaluate_memcompiler_planner_mind2web.py" "${EVAL_ARGS[@]}" "$@"
echo "[eval] done."
