#!/usr/bin/env python3
"""Model path helpers for MemPrism and inherited benchmark scripts.

The training scripts accept a short model name such as
``Qwen2.5-VL-3B-Instruct``. They first look in a configurable local cache and
fall back to a Hugging Face model id.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


DEFAULT_MODEL_NAME = "Qwen2.5-VL-3B-Instruct"
DEFAULT_MODEL_ROOT = os.environ.get(
    "MEMPRISM_MODEL_CACHE",
    os.environ.get("HF_HOME", "~/.cache/memprism/models"),
)
DEFAULT_HF_ORG = "Qwen"


def is_model_dir(path: str | os.PathLike[str]) -> bool:
    """Return True when *path* looks like a Hugging Face model directory."""
    model_dir = Path(path).expanduser()
    return model_dir.is_dir() and (model_dir / "config.json").is_file()


def model_basename(model_name_or_path: str) -> str:
    """Return the last path component for local paths or HF ids."""
    normalized = str(model_name_or_path).rstrip("/\\")
    return normalized.split("/")[-1].split("\\")[-1]


def hf_model_id(model_name: str, hf_org: str = DEFAULT_HF_ORG) -> str:
    """Normalize a short model name to a Hugging Face model id."""
    if "/" in model_name:
        return model_name
    return f"{hf_org}/{model_name}"


def resolve_model_path(
    model_name: str | None = None,
    model_root: str | os.PathLike[str] | None = None,
    hf_org: str = DEFAULT_HF_ORG,
) -> str:
    """Resolve a model name/path to the path consumed by verl.

    Resolution order:
    1. If *model_name* is an existing local HF model directory, return it.
    2. If ``<model_root>/<basename(model_name)>`` is a complete model
       directory, return that local path.
    3. Return the Hugging Face id, so transformers/vLLM can download it.
    """
    selected = model_name or DEFAULT_MODEL_NAME
    expanded = Path(selected).expanduser()
    if is_model_dir(expanded):
        return str(expanded)

    root = Path(model_root or os.environ.get("MODEL_ROOT", DEFAULT_MODEL_ROOT)).expanduser()
    local_candidate = root / model_basename(selected)
    if is_model_dir(local_candidate):
        return str(local_candidate)

    return hf_model_id(selected, hf_org=hf_org)


def main() -> int:
    parser = argparse.ArgumentParser(description="Resolve a MemPrism model path")
    parser.add_argument("--model-name", default=os.environ.get("MODEL_NAME", DEFAULT_MODEL_NAME))
    parser.add_argument("--model-root", default=os.environ.get("MODEL_ROOT", DEFAULT_MODEL_ROOT))
    parser.add_argument("--hf-org", default=os.environ.get("MODEL_HF_ORG", DEFAULT_HF_ORG))
    parser.add_argument("--basename", action="store_true", help="Print only the resolved model basename")
    args = parser.parse_args()

    resolved = resolve_model_path(args.model_name, args.model_root, args.hf_org)
    if args.basename:
        print(model_basename(resolved))
    else:
        print(resolved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
