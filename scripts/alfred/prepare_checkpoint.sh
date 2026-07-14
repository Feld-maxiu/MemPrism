#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"
load_alfred_config "${1:-}"

: "${SOURCE_CHECKPOINT:?set SOURCE_CHECKPOINT in the config}"
: "${DISTILL_DATA:?set DISTILL_DATA in the config}"
CALIBRATION_OUTPUT_DIR="${CALIBRATION_OUTPUT_DIR:-${MEMCOMPILER_ROOT}/outputs/alfred/calibration}"

command=(
  "${EMBENCH_PY}"
  "${MEMCOMPILER_ROOT}/scripts/recalibrate_alfred_view_policy.py"
  --source-checkpoint "${SOURCE_CHECKPOINT}"
  --distill-data "${DISTILL_DATA}"
  --output-dir "${CALIBRATION_OUTPUT_DIR}"
  --alphas 0.5
)
exec "${command[@]}"
