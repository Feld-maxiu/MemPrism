#!/usr/bin/env python3
"""Create tiny local parquet files for ALFWORLD smoke evaluation.

The verl ALFWORLD loop only needs a prompt dataset to decide batch sizes and
data_source labels.  Environment observations are produced online by
ALFWORLD, so these rows intentionally contain minimal prompts.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _rows(size: int, split: str) -> list[dict]:
    return [
        {
            "data_source": "alfworld_smoke",
            "prompt": [{"role": "user", "content": ""}],
            "ability": "agent",
            "extra_info": {"split": split, "index": idx},
        }
        for idx in range(size)
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/alfworld_eval_data/text")
    parser.add_argument("--train-size", type=int, default=1)
    parser.add_argument("--val-size", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        from datasets import Dataset
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency: datasets. Run this script inside the MemCompiler "
            "environment used by verl."
        ) from exc

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train.parquet"
    test_path = output_dir / "test.parquet"

    Dataset.from_list(_rows(args.train_size, "train")).to_parquet(str(train_path))
    Dataset.from_list(_rows(args.val_size, "test")).to_parquet(str(test_path))

    print(f"Wrote train parquet: {train_path}")
    print(f"Wrote test parquet: {test_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
