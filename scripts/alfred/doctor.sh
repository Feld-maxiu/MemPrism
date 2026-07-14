#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"
load_alfred_config "${1:-}"

require_dir "${MEMCOMPILER_ROOT}"
require_dir "${EMBODIEDBENCH_ROOT}"
require_dir "${ALFRED_ROOT}"
require_executable "${EMBENCH_PY}"
require_executable "${MEMCOMPILER_PY}"
require_file "${ALFRED_ROOT}/data/splits/oct21.json"
require_file "${PLANNER_CHECKPOINT}"

echo "MemCompiler:    ${MEMCOMPILER_ROOT}"
echo "EmbodiedBench:  ${EMBODIEDBENCH_ROOT}"
echo "ALFRED:         ${ALFRED_ROOT}"
"${EMBENCH_PY}" -c 'import sys, torch, ai2thor; print("sim python", sys.version.split()[0], "torch", torch.__version__, "ai2thor", getattr(ai2thor, "__version__", "unknown"))'
"${MEMCOMPILER_PY}" -c 'import sys, torch, sglang; print("server python", sys.version.split()[0], "torch", torch.__version__, "sglang", getattr(sglang, "__version__", "unknown"))'

PATCH="${MEMCOMPILER_ROOT}/third_party/embodiedbench/alfred_sync.patch"
if git -C "${EMBODIEDBENCH_ROOT}" apply --reverse --check "${PATCH}" >/dev/null 2>&1; then
  echo "EmbodiedBench ALFRED patch: applied"
else
  echo "[ERROR] EmbodiedBench ALFRED patch is not applied" >&2
  exit 2
fi

echo "ALFRED preflight passed."
