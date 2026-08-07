#!/usr/bin/env bash
# Canonical MemPrism Router GRPO entry point for ALFWorld.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/run_grpo_planner_alfworld.sh" "$@"
