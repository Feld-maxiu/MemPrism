#!/usr/bin/env bash
set -euo pipefail

PHI_MODEL="${PHI_MODEL:-/home/Administrator/models/Qwen3-VL-2B-Instruct}"
POLICY_MODEL="${POLICY_MODEL:-/home/Administrator/models/Qwen2.5-VL-7B-Instruct}"
PHI_PORT="${PHI_PORT:-8001}"
POLICY_PORT="${POLICY_PORT:-8000}"

PLANNER_CKPT="${1:-checkpoints/planner_alfworld_minilm_v2_d1_soft1_cosine50/d1_epoch_30.pt}"
TRAJ_OUT="${2:-results/alfworld_memcompiler_planner_trajectories.jsonl}"
METRICS_OUT="${3:-results/alfworld_memcompiler_planner_metrics.json}"

set +u
source /home/Administrator/miniconda3/etc/profile.d/conda.sh
conda activate MemCompiler
set -u

cleanup() {
    echo "[cleanup] stopping vLLM servers..."
    kill "$PHI_PID" 2>/dev/null || true
    kill "$POLICY_PID" 2>/dev/null || true
    wait "$PHI_PID" 2>/dev/null || true
    wait "$POLICY_PID" 2>/dev/null || true
    echo "[cleanup] done."
}
trap cleanup EXIT

echo "[vllm] starting phi server on port $PHI_PORT ..."
CUDA_VISIBLE_DEVICES=0,1 vllm serve "$PHI_MODEL" \
    --port "$PHI_PORT" \
    --gpu-memory-utilization 0.90 \
    --max-model-len 8192 &
PHI_PID=$!

echo "[vllm] starting policy server on port $POLICY_PORT ..."
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 vllm serve "$POLICY_MODEL" \
    --port "$POLICY_PORT" \
    --gpu-memory-utilization 0.90 \
    --max-model-len 8192 &
POLICY_PID=$!

echo "[vllm] waiting for servers to be ready..."
for i in $(seq 1 120); do
    phi_ok=0
    policy_ok=0
    curl -s "http://localhost:$PHI_PORT/health" >/dev/null 2>&1 && phi_ok=1 || true
    curl -s "http://localhost:$POLICY_PORT/health" >/dev/null 2>&1 && policy_ok=1 || true
    if [ "$phi_ok" -eq 1 ] && [ "$policy_ok" -eq 1 ]; then
        echo "[vllm] both servers ready."
        break
    fi
    sleep 2
done

echo "[eval] running MemCompiler planner evaluation..."
python scripts/evaluate_memcompiler_planner_alfworld.py \
    --planner-checkpoint "$PLANNER_CKPT" \
    --split eval_in_distribution \
    --max-steps 50 \
    --run-full-split \
    --model-name "$POLICY_MODEL" \
    --qwen-model-path "$PHI_MODEL" \
    --api-base "http://localhost:$POLICY_PORT/v1" \
    --phi-api-base "http://localhost:$PHI_PORT/v1" \
    --trajectory-out "$TRAJ_OUT" \
    --metrics-out "$METRICS_OUT" \
    --save-view-dir "${TRAJ_OUT%.jsonl}_views" \
    --save-view-every 1

echo "[eval] done."
