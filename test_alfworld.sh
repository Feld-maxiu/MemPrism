#!/usr/bin/env bash
set -euo pipefail
set -x

# Usage:
#   bash test_alfworld.sh [hf|vllm|sglang] [hydra overrides...]
#
# Evaluate a base model or a saved verl checkpoint on ALFWORLD. To evaluate a
# checkpoint, set RESUME_PATH=/path/to/global_step_x before running.

if [[ $# -gt 0 && "$1" != *=* ]]; then
    ENGINE="$1"
    shift
else
    # Default eval to the HF rollout so Qwen2.5-VL can run without depending
    # on the local vLLM vision-kernel stack.
    ENGINE="${ENGINE:-hf}"
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/agent_system/environments/env_package/alfworld:${PYTHONPATH:-}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-${HOME}/.cache/alfworld}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
if [[ "${ENGINE}" == "vllm" ]]; then
    export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
fi
export HIGHLIGHT_CONFIGS="${HIGHLIGHT_CONFIGS:-[Observation]:0,0,255;[Action]:255,0,0}"

if [[ "${ENGINE}" == "hf" ]]; then
    DEFAULT_ATTN_IMPLEMENTATION="sdpa"
    DEFAULT_USE_REMOVE_PADDING="False"
    DEFAULT_HF_USE_CACHE="False"
else
    DEFAULT_ATTN_IMPLEMENTATION="flash_attention_2"
    DEFAULT_USE_REMOVE_PADDING="True"
    DEFAULT_HF_USE_CACHE="True"
fi
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-${DEFAULT_ATTN_IMPLEMENTATION}}"
USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-${DEFAULT_USE_REMOVE_PADDING}}"
HF_USE_CACHE="${HF_USE_CACHE:-${DEFAULT_HF_USE_CACHE}}"

USE_OCR="${USE_OCR:-false}"
if [[ "$USE_OCR" == "true" || "$USE_OCR" == "True" || "$USE_OCR" == "1" ]]; then
    MODE="${MODE:-visual}"
    MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
else
    MODE="${MODE:-text}"
    MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-5120}"
fi

MODEL_ROOT="${MODEL_ROOT:-${MEMPRISM_MODEL_CACHE:-${HF_HOME:-${HOME}/.cache/memprism/models}}}"
if [[ -n "${MODEL_PATH:-}" ]]; then
    MODEL_NAME="${MODEL_NAME:-${MODEL_PATH##*/}}"
else
    MODEL_NAME="${MODEL_NAME:-Qwen2.5-VL-3B-Instruct}"
    MODEL_PATH="$(python3 "${REPO_ROOT}/models/model_utils.py" --model-name "${MODEL_NAME}" --model-root "${MODEL_ROOT}")"
fi
MODEL_TAG="${MODEL_TAG:-${MODEL_NAME##*/}}"
MODEL_TAG="${MODEL_TAG//\//_}"
echo "Resolved model: MODEL_NAME=${MODEL_NAME}, MODEL_PATH=${MODEL_PATH}"

NUM_GPUS="${NUM_GPUS:-1}"
NNODES="${NNODES:-1}"
TRAIN_DATA_SIZE="${TRAIN_DATA_SIZE:-${NUM_GPUS}}"
VAL_DATA_SIZE="${VAL_DATA_SIZE:-8}"
GROUP_SIZE="${GROUP_SIZE:-1}"
TP_SIZE="${TP_SIZE:-1}"
SEED="${SEED:-0}"
MAX_STEPS="${MAX_STEPS:-50}"
HISTORY_LENGTH="${HISTORY_LENGTH:-50}"
NUM_CPUS_PER_ENV_WORKER="${NUM_CPUS_PER_ENV_WORKER:-0.1}"
EVAL_DATASET="${EVAL_DATASET:-eval_in_distribution}"

PROJECT_NAME="${PROJECT_NAME:-MemPrism_alfworld}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-eval_${MODE}_${MODEL_TAG}_seed${SEED}}"
CKPT_DIR="${CKPT_DIR:-checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}}"

PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-1}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}"
LOGGER="${LOGGER:-['console']}"

RESUME_OVERRIDES=(trainer.resume_mode="${RESUME_MODE:-disable}")
if [[ -n "${RESUME_PATH:-}" ]]; then
    RESUME_OVERRIDES=(trainer.resume_mode=resume_path trainer.resume_from_path="${RESUME_PATH}")
fi

python3 -m examples.data_preprocess.prepare \
    --mode "${MODE}" \
    --train_data_size "${TRAIN_DATA_SIZE}" \
    --val_data_size "${VAL_DATA_SIZE}"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator="${ADV_ESTIMATOR:-grpo}" \
    data.train_files="${HOME}/data/verl-agent/${MODE}/train.parquet" \
    data.val_files="${HOME}/data/verl-agent/${MODE}/test.parquet" \
    data.train_batch_size="${TRAIN_DATA_SIZE}" \
    data.val_batch_size="${VAL_DATA_SIZE}" \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH:-512}" \
    data.filter_overlong_prompts=False \
    data.truncation="${TRUNCATION:-right}" \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.attn_implementation="${ATTN_IMPLEMENTATION}" \
    actor_rollout_ref.actor.optim.lr="${LR:-1e-6}" \
    actor_rollout_ref.model.use_remove_padding="${USE_REMOVE_PADDING}" \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE_PER_GPU}" \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TP_SIZE}" \
    actor_rollout_ref.rollout.name="${ENGINE}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION:-0.5}" \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager="${ENFORCE_EAGER:-True}" \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.use_cache="${HF_USE_CACHE}" \
    actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE:-0.0}" \
    actor_rollout_ref.rollout.val_kwargs.do_sample="${VAL_DO_SAMPLE:-False}" \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef="${INVALID_ACTION_PENALTY_COEF:-0.1}" \
    algorithm.use_kl_in_reward=False \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed="${SEED}" \
    env.max_steps="${MAX_STEPS}" \
    env.history_length="${HISTORY_LENGTH}" \
    env.rollout.n="${GROUP_SIZE}" \
    env.alfworld.eval_dataset="${EVAL_DATASET}" \
    env.resources_per_worker.num_cpus="${NUM_CPUS_PER_ENV_WORKER}" \
    ocr.use_ocr="${USE_OCR}" \
    ocr.max_workers="${OCR_MAX_WORKERS:-64}" \
    ocr.font_size="${OCR_FONT_SIZE:-10}" \
    ocr.max_width="${OCR_MAX_WIDTH:-392}" \
    ocr.agent_select_compression.enable="${COMPRESSION_ENABLE:-false}" \
    trainer.critic_warmup=0 \
    trainer.logger="${LOGGER}" \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.n_gpus_per_node="${NUM_GPUS}" \
    trainer.nnodes="${NNODES}" \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.total_epochs=1 \
    trainer.val_before_train=True \
    trainer.val_only=True \
    trainer.default_local_dir="${CKPT_DIR}" \
    "${RESUME_OVERRIDES[@]}" \
    "$@"
