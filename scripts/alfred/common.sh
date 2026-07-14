#!/usr/bin/env bash

load_alfred_config() {
  local config="${1:-${ALFRED_CONFIG:-}}"
  if [[ -z "${config}" || ! -f "${config}" ]]; then
    echo "[ERROR] pass configs/alfred/paper.env or set ALFRED_CONFIG" >&2
    return 2
  fi
  set -a
  # shellcheck disable=SC1090
  source "${config}"
  set +a
}

require_file() {
  [[ -f "$1" ]] || { echo "[ERROR] required file not found: $1" >&2; return 2; }
}

require_dir() {
  [[ -d "$1" ]] || { echo "[ERROR] required directory not found: $1" >&2; return 2; }
}

require_executable() {
  [[ -x "$1" ]] || { echo "[ERROR] Python executable not found: $1" >&2; return 2; }
}
