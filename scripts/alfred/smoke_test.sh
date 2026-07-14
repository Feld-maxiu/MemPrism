#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"
load_alfred_config "${1:-}"

export EVAL_SETS="${SMOKE_EVAL_SET:-base}"
export DOWN_SAMPLE="${SMOKE_DOWN_SAMPLE:-0.02}"
export NUM_WORKERS=1
export WORKER_DISPLAYS="${SMOKE_DISPLAY:-1.0}"
export EXP_NAME="${EXP_NAME:-memcompiler-alfred-smoke-$(date +%Y%m%d-%H%M%S)}"
export CUDA_DEVICES="${CUDA_DEVICES:-${MODEL_GPU:-0}}"
export PHI_CUDA_DEVICES="${PHI_CUDA_DEVICES:-${PHI_GPU:-1}}"

exec bash "${MEMCOMPILER_ROOT}/scripts/run_eb_alfred_memcompiler_planner.sh"
