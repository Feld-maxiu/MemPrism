#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MIND2WEB_DATA="${MIND2WEB_DATA:-/home/Administrator/.cache/Mind2Web_ms}"
SPLITS="${SPLITS:-train}"
PIPELINE_STEP="${PIPELINE_STEP:-prepare+B+preprocess}"
TRAJECTORY_OUT="${TRAJECTORY_OUT:-data/memcompiler/reference_policy_mind2web_train.jsonl}"
DISTILL_OUT="${DISTILL_OUT:-data/memcompiler/mind2web_distill_train.pt}"
DISTILL_JSONL="${DISTILL_JSONL:-logs/memcompiler/mind2web_distill_train.jsonl}"
PREPROCESSED_OUTPUT_DIR="${PREPROCESSED_OUTPUT_DIR:-data/memcompiler/preprocessed}"
PREPROCESS_PREFIX="${PREPROCESS_PREFIX:-mind2web_train}"
PREPROCESS_DATASET_NAME="${PREPROCESS_DATASET_NAME:-mind2web}"
TEACHER_PRESET="${TEACHER_PRESET:-deepseek}"
TEACHER_MODEL="${TEACHER_MODEL:-}"
TEACHER_BASE_URL="${TEACHER_BASE_URL:-}"
TEACHER_API_KEY_ENV="${TEACHER_API_KEY_ENV:-}"
WINDOW_SUMMARY_CHANNEL="${WINDOW_SUMMARY_CHANNEL:-action_frequency}"
PHI_BACKEND="${PHI_BACKEND:-vllm}"
QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-/home/Administrator/models/Qwen3-VL-2B-Instruct}"
PHI_API_BASE="${PHI_API_BASE:-http://localhost:8001/v1}"
PHI_MODEL_NAME="${PHI_MODEL_NAME:-/home/Administrator/models/Qwen2.5-VL-7B-Instruct}"
PHI_MAX_NEW_TOKENS="${PHI_MAX_NEW_TOKENS:-1024}"
PHI_TIMEOUT="${PHI_TIMEOUT:-300}"
CANONICAL_DISTILL="${CANONICAL_DISTILL:-}"

OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/planner_mind2web_minilm_d1}"
TRAIN_NPROC="${TRAIN_NPROC:-4}"
D1_EPOCHS="${D1_EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-256}"
LR="${LR:-1e-4}"
SAVE_EVERY="${SAVE_EVERY:-1}"
VAL_RATIO="${VAL_RATIO:-0.02}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-7}"
MAX_DISTILL_RECORDS="${MAX_DISTILL_RECORDS:-}"

WANDB="${WANDB:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-memcompiler-view}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-mind2web-planner-d1}"

set +u
if [[ -f /home/Administrator/miniconda3/etc/profile.d/conda.sh ]]; then
    source /home/Administrator/miniconda3/etc/profile.d/conda.sh
    conda activate MemCompiler
fi
set -u

export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HOME="${HF_HOME:-/home/Administrator/models}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/Administrator/models}"

TEACHER_ARGS=()
if [[ -n "${TEACHER_MODEL}" ]]; then
    TEACHER_ARGS+=(--model "${TEACHER_MODEL}")
fi
if [[ -n "${TEACHER_BASE_URL}" ]]; then
    TEACHER_ARGS+=(--base-url "${TEACHER_BASE_URL}")
fi
if [[ -n "${TEACHER_API_KEY_ENV}" ]]; then
    TEACHER_ARGS+=(--api-key-env "${TEACHER_API_KEY_ENV}")
fi

if [[ -n "${CANONICAL_DISTILL}" ]]; then
    DISTILL_DATA="${CANONICAL_DISTILL}"
else
    DISTILL_DATA="${PREPROCESSED_OUTPUT_DIR}/${PREPROCESS_PREFIX}_distill.pt"
    echo "[pipeline] running offline Mind2Web prepare -> Step B -> preprocess ..."
    # The Mind2Web pipeline internally enforces --offline-reference-only and --no-dpo.
    python "${REPO_ROOT}/scripts/run_mind2web_distill_pipeline.py" \
        --mind2web-data "${MIND2WEB_DATA}" \
        --splits ${SPLITS} \
        --step "${PIPELINE_STEP}" \
        --trajectory-out "${TRAJECTORY_OUT}" \
        --distill-out "${DISTILL_OUT}" \
        --distill-jsonl "${DISTILL_JSONL}" \
        --preprocessed-output-dir "${PREPROCESSED_OUTPUT_DIR}" \
        --preprocess-prefix "${PREPROCESS_PREFIX}" \
        --preprocess-dataset-name "${PREPROCESS_DATASET_NAME}" \
        --teacher-preset "${TEACHER_PRESET}" \
        --window-summary-channel "${WINDOW_SUMMARY_CHANNEL}" \
        --phi-backend "${PHI_BACKEND}" \
        --qwen-model-path "${QWEN_MODEL_PATH}" \
        --phi-api-base "${PHI_API_BASE}" \
        --phi-model-name "${PHI_MODEL_NAME}" \
        --phi-max-new-tokens "${PHI_MAX_NEW_TOKENS}" \
        --phi-timeout "${PHI_TIMEOUT}" \
        "${TEACHER_ARGS[@]}"
fi

if [[ ! -f "${DISTILL_DATA}" ]]; then
    echo "[train] ERROR: canonical distill data not found: ${DISTILL_DATA}" >&2
    exit 1
fi

TRAIN_ARGS=(
    --distill-data "${DISTILL_DATA}"
    --stage "d1"
    --feature-mode "encoder"
    --output-dir "${OUTPUT_DIR}"
    --d1-epochs "${D1_EPOCHS}"
    --batch-size "${BATCH_SIZE}"
    --lr "${LR}"
    --save-every "${SAVE_EVERY}"
    --val-ratio "${VAL_RATIO}"
    --num-workers "${NUM_WORKERS}"
    --seed "${SEED}"
)

if [[ -n "${MAX_DISTILL_RECORDS}" ]]; then
    TRAIN_ARGS+=(--max-distill-records "${MAX_DISTILL_RECORDS}")
fi

if [[ "${WANDB}" = "1" ]]; then
    TRAIN_ARGS+=(
        --wandb
        --wandb-project "${WANDB_PROJECT}"
        --wandb-run-name "${WANDB_RUN_NAME}"
        --wandb-tags mind2web planner-d1
    )
fi

echo "[train] launching Mind2Web planner D1 SFT ..."
# training entry: python "${REPO_ROOT}/scripts/train_memcompiler_view_planner.py"
torchrun --standalone --nproc_per_node="${TRAIN_NPROC}" \
    "${REPO_ROOT}/scripts/train_memcompiler_view_planner.py" \
    "${TRAIN_ARGS[@]}" \
    "$@"

echo "[train] done."
