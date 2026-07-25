#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"
load_alfred_config "${1:-}"
shift || true

require_dir "${MEMCOMPILER_ROOT}"
require_dir "${EMBODIEDBENCH_ROOT}"
require_dir "${ALFRED_ROOT}"
require_file "${ALFRED_ROOT}/data/splits/oct21.json"
require_dir "${ALFRED_ROOT}/data/json_2.1.0/train"
require_file "${INIT_CHECKPOINT}"
require_file "${REF_CHECKPOINT:-${INIT_CHECKPOINT}}"
require_executable "${EMBENCH_PY}"
require_executable "${MEMCOMPILER_PY}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
PHI_MODEL_PATH="${PHI_MODEL_PATH:-Qwen/Qwen3.5-2B}"
SERVER_PORT="${SERVER_PORT:-8000}"
PHI_SERVER_PORT="${PHI_SERVER_PORT:-8001}"
OUTPUT_DIR="${OUTPUT_DIR:-${MEMCOMPILER_ROOT}/outputs/alfred/grpo-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "${OUTPUT_DIR}"

TASK_SERVER_PID=""
PHI_SERVER_PID=""
cleanup() {
  [[ -z "${TASK_SERVER_PID}" ]] || kill "${TASK_SERVER_PID}" 2>/dev/null || true
  [[ -z "${PHI_SERVER_PID}" ]] || kill "${PHI_SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

server_has_model() {
  local port="$1"
  local model="$2"
  local expected="${model##*/}"
  curl -fsS "http://localhost:${port}/v1/models" 2>/dev/null | grep -Fq "${expected}"
}

wait_for_model() {
  local port="$1"
  local model="$2"
  local pid="$3"
  local label="$4"
  for _ in $(seq 1 180); do
    if server_has_model "${port}" "${model}"; then
      echo "[INFO] ${label} ready on port ${port}"
      return 0
    fi
    if [[ -n "${pid}" ]] && ! kill -0 "${pid}" 2>/dev/null; then
      echo "[ERROR] ${label} exited during startup" >&2
      return 1
    fi
    sleep 2
  done
  echo "[ERROR] ${label} did not become ready" >&2
  return 1
}

if curl -fsS "http://localhost:${SERVER_PORT}/v1/models" >/dev/null 2>&1; then
  server_has_model "${SERVER_PORT}" "${MODEL_PATH}" || {
    echo "[ERROR] port ${SERVER_PORT} serves a different model" >&2
    exit 3
  }
elif [[ "${START_SERVER:-1}" == "1" ]]; then
  task_server_command=(
    "${MEMCOMPILER_PY}" -m sglang.launch_server
    --model-path "${MODEL_PATH}"
    --host 0.0.0.0
    --port "${SERVER_PORT}"
    --trust-remote-code
    --context-length 32000
    --tp-size 1
    --dp-size "${TASK_DP_SIZE:-1}"
    --mem-fraction-static 0.55
  )
  CUDA_VISIBLE_DEVICES="${TASK_GPUS:-${MODEL_GPU:-0}}" "${task_server_command[@]}" >"${OUTPUT_DIR}/task_server.log" 2>&1 &
  TASK_SERVER_PID=$!
else
  echo "[ERROR] task server is unavailable" >&2
  exit 3
fi
wait_for_model "${SERVER_PORT}" "${MODEL_PATH}" "${TASK_SERVER_PID}" "task VLM"

if curl -fsS "http://localhost:${PHI_SERVER_PORT}/v1/models" >/dev/null 2>&1; then
  server_has_model "${PHI_SERVER_PORT}" "${PHI_MODEL_PATH}" || {
    echo "[ERROR] port ${PHI_SERVER_PORT} serves a different model" >&2
    exit 3
  }
elif [[ "${START_PHI_SERVER:-1}" == "1" ]]; then
  phi_server_command=(
    "${MEMCOMPILER_PY}" -m sglang.launch_server
    --model-path "${PHI_MODEL_PATH}"
    --host 0.0.0.0
    --port "${PHI_SERVER_PORT}"
    --trust-remote-code
    --context-length 8192
    --tp-size 1
    --dp-size "${PHI_DP_SIZE:-1}"
    --mem-fraction-static 0.35
  )
  CUDA_VISIBLE_DEVICES="${PHI_GPUS:-${PHI_GPU:-1}}" "${phi_server_command[@]}" >"${OUTPUT_DIR}/phi_server.log" 2>&1 &
  PHI_SERVER_PID=$!
else
  echo "[ERROR] Phi server is unavailable" >&2
  exit 3
fi
wait_for_model "${PHI_SERVER_PORT}" "${PHI_MODEL_PATH}" "${PHI_SERVER_PID}" "Phi"

export MEMCOMPILER_ROOT EMBODIEDBENCH_ROOT
export PYTHONPATH="${MEMCOMPILER_ROOT}:${EMBODIEDBENCH_ROOT}:${PYTHONPATH:-}"
export remote_url="http://localhost:${SERVER_PORT}/v1"
export PHI_API_BASE="http://localhost:${PHI_SERVER_PORT}/v1"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export ALFRED_SPLIT_PATH="${EMBODIEDBENCH_ROOT}/embodiedbench/envs/eb_alfred/data/splits/splits.json"
export EB_ALFRED_X_DISPLAYS="${WORKER_DISPLAYS:-1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7}"

WANDB_ARGS=()
if [[ "${WANDB:-0}" == "1" ]]; then
  WANDB_ARGS+=(--wandb --wandb-project "${WANDB_PROJECT:-memcompiler-alfred-grpo}")
  WANDB_ARGS+=(--wandb-mode "${WANDB_MODE:-online}")
  [[ -z "${WANDB_ENTITY:-}" ]] || WANDB_ARGS+=(--wandb-entity "${WANDB_ENTITY}")
  [[ -z "${WANDB_NAME:-}" ]] || WANDB_ARGS+=(--wandb-run-name "${WANDB_NAME}")
fi

RESUME_ARGS=()
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  RESUME_ARGS+=(--resume-checkpoint "${RESUME_CHECKPOINT}")
fi

train_command=(
  "${EMBENCH_PY}"
  "${MEMCOMPILER_ROOT}/scripts/train_grpo_planner_eb_alfred.py"
  --alfred-root "${ALFRED_ROOT}"
  --init-checkpoint "${INIT_CHECKPOINT}"
  --ref-checkpoint "${REF_CHECKPOINT:-${INIT_CHECKPOINT}}"
  --output-dir "${OUTPUT_DIR}"
  --iterations "${ITERATIONS:-100}"
  --tasks-per-iteration "${TASKS_PER_ITERATION:-8}"
  --group-size "${GROUP_SIZE:-16}"
  --num-workers "${NUM_WORKERS:-8}"
  --worker-displays "${WORKER_DISPLAYS:-1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7}"
  --max-steps "${MAX_STEPS:-30}"
  --max-planner-attempts "${MAX_PLANNER_ATTEMPTS:-60}"
  --progress-reward-coef "${PROGRESS_REWARD_COEF:-0.2}"
  --device "${TRAIN_DEVICE:-cuda:2}"
  --planner-device "${PLANNER_DEVICE:-cpu}"
  --planner-text-model-name "${PLANNER_TEXT_MODEL:-sentence-transformers/all-MiniLM-L6-v2}"
  --model-name "${MODEL_NAME:-Qwen2.5-VL-7B-Instruct}"
  --phi-model-name "${PHI_MODEL_NAME:-Qwen3.5-2B}"
  --phi-api-base "${PHI_API_BASE}"
  --lr "${LR:-3e-6}"
  --kl-coef "${KL_COEF:-0.2}"
  --entropy-coef "${ENTROPY_COEF:-0.0}"
  --clip-eps "${CLIP_EPS:-0.2}"
  --update-batch-size "${UPDATE_BATCH_SIZE:-512}"
  --rollout-temperature "${ROLLOUT_TEMPERATURE:-1.0}"
  --val-every "${VAL_EVERY:-10}"
  --val-workers "${VAL_WORKERS:-8}"
  --val-sets "${EVAL_SETS:-base,common_sense,complex_instruction}"
  --seed "${SEED:-7}"
)
train_command+=("${WANDB_ARGS[@]}" "${RESUME_ARGS[@]}" "$@")
"${train_command[@]}" 2>&1 | tee "${OUTPUT_DIR}/train.log"
