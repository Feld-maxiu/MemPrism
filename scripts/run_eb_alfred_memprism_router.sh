#!/usr/bin/env bash
# Canonical MemPrism entry point; delegates to the legacy-compatible launcher.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/run_eb_alfred_memcompiler_planner.sh" "$@"
