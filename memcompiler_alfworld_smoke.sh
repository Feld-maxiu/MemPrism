#!/usr/bin/env bash
set -euo pipefail
set -x

# Usage:
#   bash memcompiler_alfworld_smoke.sh [script args...]
#
# Lightweight MemCompiler-on-ALFWORLD smoke test. This does not load Qwen,
# vLLM, or the verl trainer; it exercises ALFWORLD env management,
# MemCompilerAgent event recording, and optical view compilation.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/agent_system/environments/env_package/alfworld:${PYTHONPATH:-}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-${HOME}/.cache/alfworld}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

python3 "${REPO_ROOT}/scripts/check_memcompiler_alfworld_loop.py" \
    --alfworld-data "${ALFWORLD_DATA}" \
    --split "${EVAL_DATASET:-eval_in_distribution}" \
    --seed "${SEED:-0}" \
    --env-num "${ENV_NUM:-1}" \
    --group-n "${GROUP_SIZE:-1}" \
    --max-steps "${MAX_STEPS:-3}" \
    --history-length "${HISTORY_LENGTH:-4}" \
    --num-cpus-per-worker "${NUM_CPUS_PER_ENV_WORKER:-0.1}" \
    "$@"
