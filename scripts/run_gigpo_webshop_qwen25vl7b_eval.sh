#!/usr/bin/env bash
# Upstream-style WebShop evaluation launcher based on:
# langfengQ/verl-agent recipe/hgpo/run_qwen2.5_7b_webshop_eval.sh

set -euo pipefail
set -x

ENGINE="${ENGINE:-vllm}"
MODEL_PATH="${MODEL_PATH:-/home/Administrator/models/Qwen2.5-VL-7B-Instruct}"
WEBSHOP_DATA_ROOT="${WEBSHOP_DATA_ROOT:-/home/Administrator/.cache/webshop}"
SEED="${SEED:-123}"

TRAIN_DATA_SIZE="${TRAIN_DATA_SIZE:-16}"
VAL_DATA_SIZE="${VAL_DATA_SIZE:-500}"
GROUP_SIZE="${GROUP_SIZE:-8}"
HISTORY_LENGTH="${HISTORY_LENGTH:-2}"
MAX_STEPS="${MAX_STEPS:-15}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-6000}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"
NUM_CPUS_PER_ENV_WORKER="${NUM_CPUS_PER_ENV_WORKER:-0.1}"
TEXT_DATA_DIR="${TEXT_DATA_DIR:-${HOME}/data/verl-agent/text}"
TRAIN_FILE="${TRAIN_FILE:-${TEXT_DATA_DIR}/train.parquet}"
VAL_FILE="${VAL_FILE:-${TEXT_DATA_DIR}/test.parquet}"

PROJECT_NAME="${PROJECT_NAME:-qwen2.5_vl_7b_webshop_eval}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-gigpo_native_qwen25vl7b_webshop_test_seed${SEED}}"
VALIDATION_DATA_DIR="${VALIDATION_DATA_DIR:-${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/outputs/webshop_eval_trajectories/${EXPERIMENT_NAME}}"

export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEBSHOP_PACKAGE_DIR="${REPO_ROOT}/agent_system/environments/env_package/webshop/webshop"
WEBSHOP_CLEAN_SITE_PACKAGES="${WEBSHOP_CLEAN_SITE_PACKAGES:-/home/Administrator/miniconda3/envs/webshop_clean/lib/python3.8/site-packages}"

if [[ "${PYTHONPATH:-}" == *"${WEBSHOP_CLEAN_SITE_PACKAGES}"* ]]; then
    echo "Removing webshop_clean site-packages from PYTHONPATH for this run."
    CLEANED_PYTHONPATH=":${PYTHONPATH}:"
    CLEANED_PYTHONPATH="${CLEANED_PYTHONPATH//:${WEBSHOP_CLEAN_SITE_PACKAGES}:/:}"
    CLEANED_PYTHONPATH="${CLEANED_PYTHONPATH#:}"
    CLEANED_PYTHONPATH="${CLEANED_PYTHONPATH%:}"
    if [ -n "${CLEANED_PYTHONPATH}" ]; then
        export PYTHONPATH="${CLEANED_PYTHONPATH}"
    else
        unset PYTHONPATH
    fi
fi

if [ -d "${WEBSHOP_DATA_ROOT}/data" ] && [ ! -e "${WEBSHOP_PACKAGE_DIR}/data" ]; then
    ln -s "${WEBSHOP_DATA_ROOT}/data" "${WEBSHOP_PACKAGE_DIR}/data"
fi

if [ -d "${WEBSHOP_DATA_ROOT}/search_engine" ]; then
    mkdir -p "${WEBSHOP_PACKAGE_DIR}/search_engine"
    for index_name in indexes indexes_100 indexes_1k indexes_100k; do
        if [ -e "${WEBSHOP_DATA_ROOT}/search_engine/${index_name}" ] && [ ! -e "${WEBSHOP_PACKAGE_DIR}/search_engine/${index_name}" ]; then
            ln -s "${WEBSHOP_DATA_ROOT}/search_engine/${index_name}" "${WEBSHOP_PACKAGE_DIR}/search_engine/${index_name}"
        fi
    done
fi

cd "${REPO_ROOT}"

if [ -f "${TRAIN_FILE}" ] && [ -f "${VAL_FILE}" ]; then
    echo "Using existing WebShop dummy parquet files:"
    echo "  train: ${TRAIN_FILE}"
    echo "  val:   ${VAL_FILE}"
else
    python3 - "${TRAIN_FILE}" "${VAL_FILE}" "${TRAIN_DATA_SIZE}" "${VAL_DATA_SIZE}" <<'PY'
import os
import sys

from datasets import Dataset


train_file, val_file, train_size, val_size = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])


def make_rows(split, size):
    return [
        {
            "data_source": "text",
            "prompt": [{"role": "user", "content": ""}],
            "ability": "agent",
            "extra_info": {"split": split, "index": idx},
        }
        for idx in range(size)
    ]


os.makedirs(os.path.dirname(train_file), exist_ok=True)
os.makedirs(os.path.dirname(val_file), exist_ok=True)
Dataset.from_list(make_rows("train", train_size)).to_parquet(train_file)
Dataset.from_list(make_rows("test", val_size)).to_parquet(val_file)
print(f"Wrote offline WebShop dummy parquet files:\n  train: {train_file}\n  val:   {val_file}")
PY
fi

python3 - <<'PY'
try:
    import gym  # noqa: F401
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing dependency: gym. Install it in the MemCompiler environment with:\n"
        "  pip install gym==0.24.0\n"
        "Then rerun this script."
    ) from exc
PY

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=hgpo \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.train_batch_size="${TRAIN_DATA_SIZE}" \
    data.val_batch_size="${VAL_DATA_SIZE}" \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.name="${ENGINE}" \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    env.env_name=Webshop \
    env.resources_per_worker.num_cpus="${NUM_CPUS_PER_ENV_WORKER}" \
    env.seed="${SEED}" \
    env.history_length="${HISTORY_LENGTH}" \
    env.max_steps="${MAX_STEPS}" \
    env.rollout.n="${GROUP_SIZE}" \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.validation_data_dir="${VALIDATION_DATA_DIR}" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=5 \
    trainer.total_epochs=160 \
    trainer.val_only=True \
    trainer.val_before_train=True "$@"
