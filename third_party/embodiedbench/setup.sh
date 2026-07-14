#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-${SCRIPT_DIR}/../../../EmbodiedBench}"
BASE_SHA=9be4e980e9cd6bcb38373cd4aab7c32724bdd401
PATCH="${SCRIPT_DIR}/alfred_sync.patch"

if [[ ! -d "${TARGET}/.git" ]]; then
  git clone https://github.com/EmbodiedBench/EmbodiedBench.git "${TARGET}"
fi

if git -C "${TARGET}" apply --reverse --check "${PATCH}" >/dev/null 2>&1; then
  echo "EmbodiedBench ALFRED patch is already applied."
  exit 0
fi

if [[ -n "$(git -C "${TARGET}" status --porcelain)" ]]; then
  echo "[ERROR] refusing to change a dirty EmbodiedBench checkout" >&2
  exit 2
fi

current="$(git -C "${TARGET}" rev-parse HEAD)"
if [[ "${current}" != "${BASE_SHA}" ]]; then
  git -C "${TARGET}" checkout --detach "${BASE_SHA}"
fi

git -C "${TARGET}" apply --check "${PATCH}"
git -C "${TARGET}" apply "${PATCH}"
echo "Patched EmbodiedBench at ${TARGET}"
