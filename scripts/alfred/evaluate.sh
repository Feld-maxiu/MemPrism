#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"
load_alfred_config "${1:-}"

export START_SERVER="${START_SERVER:-1}"
export START_PHI_SERVER="${START_PHI_SERVER:-1}"
export EVAL_SETS="${EVAL_SETS:-base,common_sense,complex_instruction}"
export NUM_WORKERS="${NUM_WORKERS:-8}"
export WORKER_DISPLAYS="${WORKER_DISPLAYS:-1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7}"
export EXP_NAME="${EXP_NAME:-memcompiler-alfred-eval-$(date +%Y%m%d-%H%M%S)}"
export CUDA_DEVICES="${CUDA_DEVICES:-${MODEL_GPU:-0}}"
export PHI_CUDA_DEVICES="${PHI_CUDA_DEVICES:-${PHI_GPU:-1}}"

exec bash "${MEMCOMPILER_ROOT}/scripts/run_eb_alfred_memcompiler_planner.sh"
