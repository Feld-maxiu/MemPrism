#!/usr/bin/env bash
set -euo pipefail

# 4xA100-friendly launcher for sparse GRPO planner training.
#
# Usage:
#   bash scripts/run_grpo_planner_alfworld.sh [extra train_grpo_planner_alfworld.py args...]
#
# Common overrides:
#   WANDB=1 POLICY_GPUS=1,2 POLICY_TP=2 PHI_GPUS=0 PHI_TP=1 TRAIN_DEVICE=cuda:3 \
#     bash scripts/run_grpo_planner_alfworld.sh --iterations 100

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PHI_MODEL="${PHI_MODEL:-/home/Administrator/models/Qwen3-VL-2B-Instruct}"
POLICY_MODEL="${POLICY_MODEL:-/home/Administrator/models/Qwen2.5-VL-7B-Instruct}"
PHI_PORT="${PHI_PORT:-8001}"
POLICY_PORT="${POLICY_PORT:-8000}"
PHI_GPUS="${PHI_GPUS:-0}"
POLICY_GPUS="${POLICY_GPUS:-1,2}"
PHI_TP="${PHI_TP:-1}"
POLICY_TP="${POLICY_TP:-2}"
PHI_GPU_MEM="${PHI_GPU_MEM:-0.90}"
POLICY_GPU_MEM="${POLICY_GPU_MEM:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

ALFWORLD_DATA="${ALFWORLD_DATA:-${HOME}/.cache/alfworld}"
INIT_CKPT="${INIT_CKPT:-checkpoints/planner_alfworld_minilm_v3_cls_w8_d1_soft1_cosine50/d1_epoch_50.pt}"
RESUME_CKPT="${RESUME_CKPT:-${RESUME_CHECKPOINT:-}}"
REF_CKPT="${REF_CKPT:-${REF_CHECKPOINT:-}}"
START_ITERATION="${START_ITERATION:-}"
NO_RESUME_OPTIMIZER="${NO_RESUME_OPTIMIZER:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/planner_alfworld_minilm_v3_cls_w8_d1_grpo_planner_kl02_lr3e6_g16_ent003}"
WANDB="${WANDB:-1}"
WANDB_PROJECT="${WANDB_PROJECT:-memcompiler-view}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-planner-grpo-d1-planner-kl02-lr3e6-g16-ent003}"

SAMPLES_PER_ITERATION="${SAMPLES_PER_ITERATION:-8}"
GROUP_SIZE="${GROUP_SIZE:-16}"
MAX_STEPS="${MAX_STEPS:-50}"
API_CONCURRENCY="${API_CONCURRENCY:-16}"
TRAIN_DEVICE="${TRAIN_DEVICE:-cuda:3}"
ITERATIONS="${ITERATIONS:-100}"
TRAIN_MODE="${TRAIN_MODE:-planner}"
LR="${LR:-3e-6}"
KL_COEF="${KL_COEF:-0.2}"
ENTROPY_COEF="${ENTROPY_COEF:-0.003}"
UPDATE_EPOCHS="${UPDATE_EPOCHS:-1}"
VAL_EVERY="${VAL_EVERY:-5}"
VAL_GAMES="${VAL_GAMES:-140}"
VAL_SPLIT="${VAL_SPLIT:-eval_in_distribution}"
DYNAMIC_GROUP_FILTER="${DYNAMIC_GROUP_FILTER:-0}"
MIXED_GROUP_MAX_BATCHES="${MIXED_GROUP_MAX_BATCHES:-4}"
MIXED_GROUP_MIN_STD="${MIXED_GROUP_MIN_STD:-1e-8}"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/agent_system/environments/env_package/alfworld:${PYTHONPATH:-}"
export ALFWORLD_DATA
export WANDB_PROJECT
export WANDB_NAME="${WANDB_RUN_NAME}"

set +u
if [ -f /home/Administrator/miniconda3/etc/profile.d/conda.sh ]; then
    source /home/Administrator/miniconda3/etc/profile.d/conda.sh
    conda activate MemCompiler
fi
set -u

cleanup() {
    echo "[cleanup] stopping vLLM servers..."
    kill "${PHI_PID:-}" 2>/dev/null || true
    kill "${POLICY_PID:-}" 2>/dev/null || true
    wait "${PHI_PID:-}" 2>/dev/null || true
    wait "${POLICY_PID:-}" 2>/dev/null || true
    echo "[cleanup] done."
}
trap cleanup EXIT

echo "[vllm] starting phi server on port ${PHI_PORT} using GPUs ${PHI_GPUS} (TP=${PHI_TP})..."
CUDA_VISIBLE_DEVICES="${PHI_GPUS}" vllm serve "${PHI_MODEL}" \
    --port "${PHI_PORT}" \
    --tensor-parallel-size "${PHI_TP}" \
    --gpu-memory-utilization "${PHI_GPU_MEM}" \
    --max-model-len "${MAX_MODEL_LEN}" &
PHI_PID=$!

echo "[vllm] starting deterministic task-policy server on port ${POLICY_PORT} using GPUs ${POLICY_GPUS} (TP=${POLICY_TP})..."
CUDA_VISIBLE_DEVICES="${POLICY_GPUS}" vllm serve "${POLICY_MODEL}" \
    --port "${POLICY_PORT}" \
    --tensor-parallel-size "${POLICY_TP}" \
    --gpu-memory-utilization "${POLICY_GPU_MEM}" \
    --max-model-len "${MAX_MODEL_LEN}" &
POLICY_PID=$!

echo "[vllm] waiting for servers..."
SERVERS_READY=0
for _ in $(seq 1 180); do
    phi_ok=0
    policy_ok=0
    curl -s "http://localhost:${PHI_PORT}/health" >/dev/null 2>&1 && phi_ok=1 || true
    curl -s "http://localhost:${POLICY_PORT}/health" >/dev/null 2>&1 && policy_ok=1 || true
    if [ "${phi_ok}" -eq 1 ] && [ "${policy_ok}" -eq 1 ]; then
        echo "[vllm] both servers ready."
        SERVERS_READY=1
        break
    fi
    sleep 2
done

if [ "${SERVERS_READY}" -ne 1 ]; then
    echo "[vllm] ERROR: servers did not become ready within timeout." >&2
    echo "[vllm] phi health: http://localhost:${PHI_PORT}/health" >&2
    echo "[vllm] policy health: http://localhost:${POLICY_PORT}/health" >&2
    exit 1
fi

WANDB_ARGS=()
if [ "${WANDB}" = "1" ]; then
    WANDB_ARGS+=(--wandb --wandb-project "${WANDB_PROJECT}" --wandb-run-name "${WANDB_RUN_NAME}")
fi

RESUME_ARGS=()
if [ -n "${RESUME_CKPT}" ]; then
    RESUME_ARGS+=(--resume-checkpoint "${RESUME_CKPT}")
fi
if [ -n "${REF_CKPT}" ]; then
    RESUME_ARGS+=(--ref-checkpoint "${REF_CKPT}")
fi
if [ -n "${START_ITERATION}" ]; then
    RESUME_ARGS+=(--start-iteration "${START_ITERATION}")
fi
if [ "${NO_RESUME_OPTIMIZER}" = "1" ]; then
    RESUME_ARGS+=(--no-resume-optimizer)
fi

FILTER_ARGS=()
if [ "${DYNAMIC_GROUP_FILTER}" = "1" ]; then
    FILTER_ARGS+=(--dynamic-group-filter)
fi

echo "[grpo] training sparse GRPO planner..."
python "${REPO_ROOT}/scripts/train_grpo_planner_alfworld.py" \
    --alfworld-data "${ALFWORLD_DATA}" \
    --init-checkpoint "${INIT_CKPT}" \
    --output-dir "${OUTPUT_DIR}" \
    --iterations "${ITERATIONS}" \
    --samples-per-iteration "${SAMPLES_PER_ITERATION}" \
    --group-size "${GROUP_SIZE}" \
    --max-steps "${MAX_STEPS}" \
    --api-base "http://localhost:${POLICY_PORT}/v1" \
    --model-name "${POLICY_MODEL}" \
    --phi-api-base "http://localhost:${PHI_PORT}/v1" \
    --phi-model-name "${PHI_MODEL}" \
    --api-concurrency "${API_CONCURRENCY}" \
    --device "${TRAIN_DEVICE}" \
    --task-temperature 0.0 \
    --rollout-temperature 1.0 \
    --model-ready-timeout "${MODEL_READY_TIMEOUT:-300}" \
    --model-ready-interval "${MODEL_READY_INTERVAL:-2}" \
    --policy-api-retries "${POLICY_API_RETRIES:-3}" \
    --policy-retry-sleep "${POLICY_RETRY_SLEEP:-2}" \
    --policy-invalid-action-retries "${POLICY_INVALID_ACTION_RETRIES:-2}" \
    --train-mode "${TRAIN_MODE}" \
    --lr "${LR}" \
    --clip-eps "${CLIP_EPS:-0.2}" \
    --kl-coef "${KL_COEF}" \
    --entropy-coef "${ENTROPY_COEF}" \
    --update-epochs "${UPDATE_EPOCHS}" \
    --val-every "${VAL_EVERY}" \
    --val-games "${VAL_GAMES}" \
    --val-split "${VAL_SPLIT}" \
    --mixed-group-max-batches "${MIXED_GROUP_MAX_BATCHES}" \
    --mixed-group-min-std "${MIXED_GROUP_MIN_STD}" \
    "${FILTER_ARGS[@]}" \
    "${RESUME_ARGS[@]}" \
    "${WANDB_ARGS[@]}" \
    "$@"

echo "[grpo] done."
