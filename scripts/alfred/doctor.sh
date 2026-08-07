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

echo "MemPrism:      ${MEMPRISM_ROOT}"
echo "EmbodiedBench:  ${EMBODIEDBENCH_ROOT}"
echo "ALFRED:         ${ALFRED_ROOT}"
"${EMBENCH_PY}" - <<'PY'
import sys
from importlib.metadata import version

import ai2thor
import numpy
import torch
import transformers

actual = {
    "python": ".".join(map(str, sys.version_info[:2])),
    "torch": torch.__version__.split("+")[0],
    "transformers": transformers.__version__,
    "numpy": numpy.__version__,
    "ai2thor": getattr(ai2thor, "__version__", "unknown"),
    "flask": version("flask"),
    "werkzeug": version("werkzeug"),
}
expected = {
    "python": "3.9",
    "torch": "2.4.0",
    "transformers": "4.57.6",
    "numpy": "1.26.4",
    "ai2thor": "2.1.0",
    "flask": "1.1.2",
    "werkzeug": "1.0.1",
}
print("sim", " ".join(f"{key}={value}" for key, value in actual.items()))
if actual != expected:
    raise SystemExit(
        "simulator environment does not match requirements/alfred-sim.txt: "
        f"expected={expected} actual={actual}"
    )
PY
"${MEMCOMPILER_PY}" - <<'PY'
import sys
import torch
import sglang
import transformers

print(
    "server python", sys.version.split()[0],
    "torch", torch.__version__,
    "transformers", transformers.__version__,
    "sglang", getattr(sglang, "__version__", "unknown"),
)
if sys.version_info[:2] != (3, 12):
    raise SystemExit("server environment requires Python 3.12")
if not torch.__version__.startswith("2.11."):
    raise SystemExit("server environment requires Torch 2.11.x")
if transformers.__version__ != "5.8.1":
    raise SystemExit("server environment requires Transformers 5.8.1")
if getattr(sglang, "__version__", "unknown") != "0.5.14":
    raise SystemExit("server environment requires SGLang 0.5.14")
PY

XORG_BIN="$(command -v Xorg || true)"
if [[ -z "${XORG_BIN}" ]]; then
  echo "[ERROR] Xorg is required for AI2-THOR; install xserver-xorg-core" >&2
  exit 2
fi
require_file "/usr/share/fonts/truetype/ubuntu/UbuntuMono-B.ttf"
echo "Xorg:          ${XORG_BIN}"
echo "Unity font:    /usr/share/fonts/truetype/ubuntu/UbuntuMono-B.ttf"

PATCH="${MEMCOMPILER_ROOT}/third_party/embodiedbench/alfred_sync.patch"
if git -C "${EMBODIEDBENCH_ROOT}" apply --reverse --check "${PATCH}" >/dev/null 2>&1; then
  echo "EmbodiedBench ALFRED patch: applied"
else
  echo "[ERROR] EmbodiedBench ALFRED patch is not applied" >&2
  exit 2
fi

echo "ALFRED preflight passed."
