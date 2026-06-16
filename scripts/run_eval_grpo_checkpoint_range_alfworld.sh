#!/usr/bin/env bash
set -euo pipefail

# Evaluate a range of MemCompiler GRPO planner checkpoints with the same
# validation rollout path used by train_grpo_planner_alfworld.py.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/planner_alfworld_minilm_v3_cls_w8_d1_grpo_planner_kl02_lr3e6_g16_ent003}"
START_ITER="${START_ITER:-71}"
END_ITER="${END_ITER:-79}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/alfworld_grpo_checkpoint_range_eval}"
SPLIT="${SPLIT:-eval_in_distribution}"
VAL_GAMES="${VAL_GAMES:-140}"
VAL_START_GAME_INDEX="${VAL_START_GAME_INDEX:-0}"
MAX_STEPS="${MAX_STEPS:-50}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda:3}"
API_CONCURRENCY="${API_CONCURRENCY:-16}"
SEED="${SEED:-7}"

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

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/agent_system/environments/env_package/alfworld:${PYTHONPATH:-}"
export ALFWORLD_DATA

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
    exit 1
fi

mkdir -p "${OUTPUT_ROOT}"

python "${REPO_ROOT}/scripts/evaluate_grpo_checkpoints_like_train.py" \
    --alfworld-data "${ALFWORLD_DATA}" \
    --checkpoint-dir "${CHECKPOINT_DIR}" \
    --start-iter "${START_ITER}" \
    --end-iter "${END_ITER}" \
    --output-root "${OUTPUT_ROOT}" \
    --split "${SPLIT}" \
    --val-games "${VAL_GAMES}" \
    --val-start-game-index "${VAL_START_GAME_INDEX}" \
    --max-steps "${MAX_STEPS}" \
    --seed "${SEED}" \
    --device "${EVAL_DEVICE}" \
    --api-base "http://localhost:${POLICY_PORT}/v1" \
    --model-name "${POLICY_MODEL}" \
    --api-concurrency "${API_CONCURRENCY}" \
    --task-temperature 0.0 \
    --max-new-tokens 256 \
    --phi-api-base "http://localhost:${PHI_PORT}/v1" \
    --phi-model-name "${PHI_MODEL}" \
    "$@"
