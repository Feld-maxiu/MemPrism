#!/usr/bin/env python3
"""Download Qwen model weights.

Examples:
    python models/download_qwen.py
    python models/download_qwen.py --model-name Qwen2.5-VL-7B-Instruct
    python models/download_qwen.py --model-name Qwen2.5-3B-Instruct
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

try:
    from models.model_utils import (
        DEFAULT_HF_ORG,
        DEFAULT_MODEL_NAME,
        DEFAULT_MODEL_ROOT,
        hf_model_id,
        is_model_dir,
        model_basename,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from models.model_utils import (
        DEFAULT_HF_ORG,
        DEFAULT_MODEL_NAME,
        DEFAULT_MODEL_ROOT,
        hf_model_id,
        is_model_dir,
        model_basename,
    )


def download_from_huggingface(repo_id: str, target_dir: Path) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub is not installed. Run: pip install huggingface_hub")
        raise SystemExit(1)

    snapshot_download(
        repo_id,
        local_dir=str(target_dir),
        local_dir_use_symlinks=False,
    )


def download_from_modelscope(repo_id: str, target_dir: Path) -> None:
    try:
        from modelscope import snapshot_download
    except ImportError:
        print("modelscope is not installed. Run: pip install modelscope")
        raise SystemExit(1)

    snapshot_download(repo_id, local_dir=str(target_dir))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a Qwen model")
    parser.add_argument("--model-name", default=os.environ.get("MODEL_NAME", DEFAULT_MODEL_NAME))
    parser.add_argument("--model-root", default=os.environ.get("MODEL_ROOT", DEFAULT_MODEL_ROOT))
    parser.add_argument("--hf-org", default=os.environ.get("MODEL_HF_ORG", DEFAULT_HF_ORG))
    parser.add_argument("--repo-id", default=None, help="Override repository id used by the selected source")
    parser.add_argument("--source", choices=["hf", "modelscope"], default="hf")
    parser.add_argument("--force", action="store_true", help="Download even if config.json already exists")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    target_dir = Path(args.model_root).expanduser() / model_basename(args.model_name)
    if is_model_dir(target_dir) and not args.force:
        print(f"Model already exists at {target_dir}")
        return 0

    target_dir.mkdir(parents=True, exist_ok=True)

    if args.repo_id is not None:
        repo_id = args.repo_id
    elif args.source == "hf":
        repo_id = hf_model_id(args.model_name, hf_org=args.hf_org)
    else:
        repo_id = hf_model_id(args.model_name, hf_org=args.hf_org)

    if args.source == "hf":
        download_from_huggingface(repo_id, target_dir)
    else:
        download_from_modelscope(repo_id, target_dir)

    print(f"Downloaded {repo_id} to {target_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
