#!/usr/bin/env bash
set -euo pipefail

AMR_MODEL="${AMR_MODEL:-/home/Administrator/models/Qwen2.5-VL-7B-Instruct}"
AMR_PORT="${AMR_PORT:-8000}"
AMR_TP="${AMR_TP:-4}"
AMR_GPUS="${AMR_GPUS:-0,1,2,3}"

PLANNER_CKPT="${1:-checkpoints/planner_alfworld_minilm_v2_d1_soft1_cosine50/d1_epoch_30.pt}"
DISTILL_DATA="${2:-data/memcompiler/preprocessed/alfworld_test_distill.pt}"
REF_POLICY="${3:-data/memcompiler/reference_policy_alfworld_train500_gpt54_hist4_promptrev2_seed1.jsonl}"
OUTPUT_PT="${4:-data/memcompiler/preprocessed/alfworld_stepd2_pairs.pt}"
OUTPUT_JSONL="${5:-data/memcompiler/preprocessed/alfworld_stepd2_pairs.jsonl}"
OUTPUT_STATS="${6:-data/memcompiler/preprocessed/alfworld_stepd2_pairs_stats.json}"
MAX_SAMPLES="${7:-20}"

set +u
source /home/Administrator/miniconda3/etc/profile.d/conda.sh
conda activate MemCompiler
set -u

cleanup() {
    echo "[cleanup] stopping vLLM AMR server..."
    kill "$AMR_PID" 2>/dev/null || true
    wait "$AMR_PID" 2>/dev/null || true
    echo "[cleanup] done."
}
trap cleanup EXIT

echo "[vllm] starting AMR server (${AMR_MODEL}) on port ${AMR_PORT} (TP=${AMR_TP}, GPUs=${AMR_GPUS}) ..."
CUDA_VISIBLE_DEVICES="${AMR_GPUS}" vllm serve "$AMR_MODEL" \
    --port "$AMR_PORT" \
    --tensor-parallel-size "$AMR_TP" \
    --gpu-memory-utilization 0.90 \
    --max-model-len 8192 &
AMR_PID=$!

echo "[vllm] waiting for AMR server to be ready..."
for i in $(seq 1 120); do
    if curl -s "http://localhost:${AMR_PORT}/health" >/dev/null 2>&1; then
        echo "[vllm] AMR server ready."
        break
    fi
    sleep 2
done

echo "[d2-pair] building Step D2 DPO pairs..."
if [ "$MAX_SAMPLES" -gt 0 ]; then
    python scripts/build_step_d2_pairs_alfworld.py \
        --planner-checkpoint "$PLANNER_CKPT" \
        --distill-data "$DISTILL_DATA" \
        --reference-policy "$REF_POLICY" \
        --api-base "http://localhost:${AMR_PORT}/v1" \
        --amr-model "$AMR_MODEL" \
        --output-pt "$OUTPUT_PT" \
        --output-jsonl "$OUTPUT_JSONL" \
        --output-stats "$OUTPUT_STATS" \
        --max-samples "$MAX_SAMPLES" \
        --save-every 5
else
    python scripts/build_step_d2_pairs_alfworld.py \
        --planner-checkpoint "$PLANNER_CKPT" \
        --distill-data "$DISTILL_DATA" \
        --reference-policy "$REF_POLICY" \
        --api-base "http://localhost:${AMR_PORT}/v1" \
        --amr-model "$AMR_MODEL" \
        --output-pt "$OUTPUT_PT" \
        --output-jsonl "$OUTPUT_JSONL" \
        --output-stats "$OUTPUT_STATS" \
        --save-every 50
fi

echo "[d2-pair] done."
