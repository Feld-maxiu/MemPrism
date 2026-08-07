#!/usr/bin/env bash
set -euo pipefail
set -x

# Usage:
#   bash train_alfworld.sh [vllm|sglang] [hydra overrides...]
#
# Server defaults are intentionally conservative. Override any value with an
# environment variable, or append Hydra overrides after the optional engine arg.

if [[ $# -gt 0 && "$1" != *=* ]]; then
    ENGINE="$1"
    shift
else
    ENGINE="${ENGINE:-vllm}"
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/agent_system/environments/env_package/alfworld:${PYTHONPATH:-}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-${HOME}/.cache/alfworld}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"

# Highlight configs: use an env var to avoid Hydra parsing issues with < >.
export HIGHLIGHT_CONFIGS="${HIGHLIGHT_CONFIGS:-[Observation]:0,0,255;[Action]:255,0,0}"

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

TRAIN_DATA_SIZE="${TRAIN_DATA_SIZE:-16}"
VAL_DATA_SIZE="${VAL_DATA_SIZE:-128}"
GROUP_SIZE="${GROUP_SIZE:-8}"
NUM_GPUS="${NUM_GPUS:-4}"
NNODES="${NNODES:-1}"
TP_SIZE="${TP_SIZE:-1}"
SEED="${SEED:-0}"
MAX_STEPS="${MAX_STEPS:-50}"
HISTORY_LENGTH="${HISTORY_LENGTH:-50}"
NUM_CPUS_PER_ENV_WORKER="${NUM_CPUS_PER_ENV_WORKER:-0.1}"
EVAL_DATASET="${EVAL_DATASET:-eval_in_distribution}"

LR="${LR:-1e-6}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-256}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-8}"
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-32}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"

ADV_ESTIMATOR="${ADV_ESTIMATOR:-grpo}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-150}"
SAVE_FREQ="${SAVE_FREQ:-10}"
TEST_FREQ="${TEST_FREQ:-10}"
LOGGER="${LOGGER:-['console']}"
PROJECT_NAME="${PROJECT_NAME:-MemPrism_alfworld}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-${ADV_ESTIMATOR}_${MODE}_${MODEL_TAG}_seed${SEED}}"
CKPT_DIR="${CKPT_DIR:-checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}}"

OCR_MAX_WORKERS="${OCR_MAX_WORKERS:-64}"
OCR_FONT_SIZE="${OCR_FONT_SIZE:-10}"
OCR_MAX_WIDTH="${OCR_MAX_WIDTH:-392}"
COMPRESSION_ENABLE="${COMPRESSION_ENABLE:-false}"
COMPRESSION_REWARD_COEF="${COMPRESSION_REWARD_COEF:-0.01}"
COMPRESSION_REWARD_EVERY_N_STEPS="${COMPRESSION_REWARD_EVERY_N_STEPS:-8}"

python3 -m examples.data_preprocess.prepare \
    --mode "${MODE}" \
    --train_data_size "${TRAIN_DATA_SIZE}" \
    --val_data_size "${VAL_DATA_SIZE}"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator="${ADV_ESTIMATOR}" \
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
    actor_rollout_ref.actor.optim.lr="${LR}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE_PER_GPU}" \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TP_SIZE}" \
    actor_rollout_ref.rollout.name="${ENGINE}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION}" \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager="${ENFORCE_EAGER:-False}" \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE:-0.4}" \
    actor_rollout_ref.rollout.val_kwargs.do_sample="${VAL_DO_SAMPLE:-True}" \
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
    ocr.max_workers="${OCR_MAX_WORKERS}" \
    ocr.font_size="${OCR_FONT_SIZE}" \
    ocr.max_width="${OCR_MAX_WIDTH}" \
    ocr.agent_select_compression.enable="${COMPRESSION_ENABLE}" \
    ocr.agent_select_compression.compression_reward_coef="${COMPRESSION_REWARD_COEF}" \
    ocr.agent_select_compression.compression_reward_every_n_steps="${COMPRESSION_REWARD_EVERY_N_STEPS}" \
    trainer.critic_warmup=0 \
    trainer.logger="${LOGGER}" \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.n_gpus_per_node="${NUM_GPUS}" \
    trainer.nnodes="${NNODES}" \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.test_freq="${TEST_FREQ}" \
    trainer.total_epochs="${TOTAL_EPOCHS}" \
    trainer.val_before_train="${VAL_BEFORE_TRAIN:-True}" \
    trainer.default_local_dir="${CKPT_DIR}" \
    "$@"
