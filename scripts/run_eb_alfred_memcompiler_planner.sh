#!/usr/bin/env bash
# EB-ALFRED evaluation with a trained MemPrism Router.
# Legacy filename retained so existing reproduction commands keep working.
# Default is safe: do not start a model server unless START_SERVER=1.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EMBODIEDBENCH_ROOT="${EMBODIEDBENCH_ROOT:-${REPO_ROOT}/../EmbodiedBench}"
EMBENCH_PY="${EMBENCH_PY:-python}"
MEMPRISM_PY="${MEMPRISM_PY:-${MEMCOMPILER_PY:-python}}"
MEMCOMPILER_PY="${MEMCOMPILER_PY:-${MEMPRISM_PY}}"

MODEL_NAME="${MODEL_NAME:-Qwen2.5-VL-7B-Instruct}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
SERVER_PORT="${SERVER_PORT:-8000}"
START_SERVER="${START_SERVER:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-0}"
TP_SIZE="${TP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-1}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.55}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32000}"

ROUTER_CHECKPOINT="${ROUTER_CHECKPOINT:-${PLANNER_CHECKPOINT:-}}"
PLANNER_CHECKPOINT="${PLANNER_CHECKPOINT:-${ROUTER_CHECKPOINT}}"
ROUTER_DEVICE="${ROUTER_DEVICE:-${PLANNER_DEVICE:-cpu}}"
PLANNER_DEVICE="${PLANNER_DEVICE:-${ROUTER_DEVICE}}"
ROUTER_TEXT_MODEL="${ROUTER_TEXT_MODEL:-${PLANNER_TEXT_MODEL:-sentence-transformers/all-MiniLM-L6-v2}}"
PLANNER_TEXT_MODEL="${PLANNER_TEXT_MODEL:-${ROUTER_TEXT_MODEL}}"
ROUTER_HISTORY_STEPS="${ROUTER_HISTORY_STEPS:-${PLANNER_HISTORY_STEPS:-2}}"
PLANNER_HISTORY_STEPS="${PLANNER_HISTORY_STEPS:-${ROUTER_HISTORY_STEPS}}"
PHI_MODEL_NAME="${PHI_MODEL_NAME:-Qwen3.5-2B}"
PHI_MODEL_PATH="${PHI_MODEL_PATH:-Qwen/Qwen3.5-2B}"
PHI_SERVER_PORT="${PHI_SERVER_PORT:-8001}"
START_PHI_SERVER="${START_PHI_SERVER:-${START_SERVER}}"
PHI_CUDA_DEVICES="${PHI_CUDA_DEVICES:-1}"
PHI_TP_SIZE="${PHI_TP_SIZE:-1}"
PHI_DP_SIZE="${PHI_DP_SIZE:-1}"
PHI_MEM_FRACTION_STATIC="${PHI_MEM_FRACTION_STATIC:-0.35}"
PHI_CONTEXT_LENGTH="${PHI_CONTEXT_LENGTH:-8192}"
SAVE_VIEW_EVERY="${SAVE_VIEW_EVERY:-1}"
USE_PHI_MODEL="${USE_PHI_MODEL:-1}"

EVAL_SETS="${EVAL_SETS:-base,common_sense,complex_instruction}"
NUM_WORKERS="${NUM_WORKERS:-8}"
WORKER_DISPLAYS="${WORKER_DISPLAYS:-1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7}"
DOWN_SAMPLE="${DOWN_SAMPLE:-1.0}"
N_SHOTS="${N_SHOTS:-10}"
EXP_NAME="${EXP_NAME:-memprism-router-$(date +%Y%m%d-%H%M%S)}"
RESOLUTION="${RESOLUTION:-500}"
ENV_FEEDBACK="${ENV_FEEDBACK:-1}"
SERVER_LOG_DIR="${SERVER_LOG_DIR:-${REPO_ROOT}/outputs/alfred/server_logs/${EXP_NAME}}"
mkdir -p "${SERVER_LOG_DIR}"

SERVER_PID=""
PHI_SERVER_PID=""
cleanup() {
  if [[ -n "${SERVER_PID}" ]]; then
    echo "[INFO] stopping SGLang server ${SERVER_PID}"
    kill "${SERVER_PID}" 2>/dev/null || true
  fi
  if [[ -n "${PHI_SERVER_PID}" ]]; then
    echo "[INFO] stopping Phi SGLang server ${PHI_SERVER_PID}"
    kill "${PHI_SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

server_has_model() {
  local port="$1"
  local model="$2"
  local expected="${model##*/}"
  curl -fsS "http://localhost:${port}/v1/models" 2>/dev/null \
    | grep -Fq "${expected}"
}

wait_for_model() {
  local port="$1"
  local model="$2"
  local pid="$3"
  local label="$4"
  local log_file="$5"
  for _ in $(seq 1 180); do
    if server_has_model "${port}" "${model}"; then
      echo "[INFO] ${label} ready on port ${port}"
      return 0
    fi
    if [[ -n "${pid}" ]] && ! kill -0 "${pid}" 2>/dev/null; then
      echo "[ERROR] ${label} exited during startup; tail ${log_file}" >&2
      tail -80 "${log_file}" >&2 || true
      return 1
    fi
    sleep 2
  done
  echo "[ERROR] ${label} did not become ready; tail ${log_file}" >&2
  tail -80 "${log_file}" >&2 || true
  return 1
}

if [[ -z "${PLANNER_CHECKPOINT}" ]]; then
  echo "[ERROR] PLANNER_CHECKPOINT is required" >&2
  exit 2
fi
if [[ ! -f "${PLANNER_CHECKPOINT}" ]]; then
  echo "[ERROR] planner checkpoint not found: ${PLANNER_CHECKPOINT}" >&2
  exit 2
fi

TASK_SERVER_LOG="${SERVER_LOG_DIR}/task_server.log"
if curl -fsS "http://localhost:${SERVER_PORT}/v1/models" >/dev/null 2>&1; then
  if ! server_has_model "${SERVER_PORT}" "${MODEL_PATH}"; then
    echo "[ERROR] port ${SERVER_PORT} is serving a different task model" >&2
    exit 3
  fi
elif [[ "${START_SERVER}" == "1" ]]; then
  echo "[INFO] starting SGLang on GPU(s) ${CUDA_DEVICES}, port ${SERVER_PORT}"
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${MEMCOMPILER_PY}" -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --port "${SERVER_PORT}" \
    --trust-remote-code \
    --context-length "${CONTEXT_LENGTH}" \
    --tp-size "${TP_SIZE}" \
    --dp-size "${DP_SIZE}" \
    --mem-fraction-static "${MEM_FRACTION_STATIC}" \
    >"${TASK_SERVER_LOG}" 2>&1 &
  SERVER_PID=$!
else
  echo "[ERROR] task server is unavailable on port ${SERVER_PORT}" >&2
  exit 3
fi
wait_for_model "${SERVER_PORT}" "${MODEL_PATH}" "${SERVER_PID}" \
  "task VLM" "${TASK_SERVER_LOG}"

PHI_SERVER_LOG="${SERVER_LOG_DIR}/phi_server.log"
if [[ "${USE_PHI_MODEL}" == "1" ]] && \
    curl -fsS "http://localhost:${PHI_SERVER_PORT}/v1/models" >/dev/null 2>&1; then
  if ! server_has_model "${PHI_SERVER_PORT}" "${PHI_MODEL_PATH}"; then
    echo "[ERROR] port ${PHI_SERVER_PORT} is serving a different Phi model" >&2
    exit 3
  fi
elif [[ "${USE_PHI_MODEL}" == "1" && "${START_PHI_SERVER}" == "1" ]]; then
  echo "[INFO] starting Phi SGLang on GPU(s) ${PHI_CUDA_DEVICES}, port ${PHI_SERVER_PORT}"
  CUDA_VISIBLE_DEVICES="${PHI_CUDA_DEVICES}" "${MEMCOMPILER_PY}" -m sglang.launch_server \
    --model-path "${PHI_MODEL_PATH}" \
    --host 0.0.0.0 \
    --port "${PHI_SERVER_PORT}" \
    --trust-remote-code \
    --context-length "${PHI_CONTEXT_LENGTH}" \
    --tp-size "${PHI_TP_SIZE}" \
    --dp-size "${PHI_DP_SIZE}" \
    --mem-fraction-static "${PHI_MEM_FRACTION_STATIC}" \
    >"${PHI_SERVER_LOG}" 2>&1 &
  PHI_SERVER_PID=$!
elif [[ "${USE_PHI_MODEL}" == "1" ]]; then
  echo "[ERROR] Phi server is unavailable on port ${PHI_SERVER_PORT}" >&2
  exit 3
fi
if [[ "${USE_PHI_MODEL}" == "1" ]]; then
  wait_for_model "${PHI_SERVER_PORT}" "${PHI_MODEL_PATH}" "${PHI_SERVER_PID}" \
    "Phi" "${PHI_SERVER_LOG}"
fi

export DISPLAY="${DISPLAY:-:1}"
export EB_ALFRED_X_DISPLAYS="${EB_ALFRED_X_DISPLAYS:-${WORKER_DISPLAYS}}"
export remote_url="${REMOTE_URL:-http://localhost:${SERVER_PORT}/v1}"
export PHI_API_BASE="${PHI_API_BASE:-http://localhost:${PHI_SERVER_PORT}/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export PYTHONPATH="${REPO_ROOT}:${EMBODIEDBENCH_ROOT}:${PYTHONPATH:-}"
export ALFRED_SPLIT_PATH="${ALFRED_SPLIT_PATH:-${EMBODIEDBENCH_ROOT}/embodiedbench/envs/eb_alfred/data/splits/splits.json}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"

cd "${REPO_ROOT}"
"${EMBENCH_PY}" -m agent_system.environments.env_package.eb_alfred.parallel_eval \
  --model_name "${MODEL_NAME}" \
  --model_type remote \
  --exp_name "${EXP_NAME}" \
  --eval_sets "${EVAL_SETS}" \
  --num_workers "${NUM_WORKERS}" \
  --down_sample_ratio "${DOWN_SAMPLE}" \
  --n_shots "${N_SHOTS}" \
  --resolution "${RESOLUTION}" \
  --env_feedback "${ENV_FEEDBACK}" \
  --router_checkpoint "${ROUTER_CHECKPOINT}" \
  --router_device "${ROUTER_DEVICE}" \
  --router_text_model_name "${ROUTER_TEXT_MODEL}" \
  --router_history_steps "${ROUTER_HISTORY_STEPS}" \
  --save_view_every "${SAVE_VIEW_EVERY}" \
  --use_phi_model "${USE_PHI_MODEL}" \
  --phi_model_name "${PHI_MODEL_NAME}" \
  --phi_api_base "${PHI_API_BASE}"
