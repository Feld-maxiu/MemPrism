#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.environments.env_package.mind2web.data import build_index_records, write_index_parquet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Evolving-RL-style lightweight Mind2Web parquet indices.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mind2web-data", type=Path, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["test_task", "test_website", "test_domain"],
        choices=["train", "test_task", "test_website", "test_domain"],
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = {"mind2web_data": str(args.mind2web_data), "splits": list(args.splits), "outputs": {}}
    combined_records = []

    for split in args.splits:
        records = build_index_records(args.mind2web_data, splits=[split])
        combined_records.extend(records)
        output_path = args.output_dir / f"{split}.parquet"
        write_index_parquet(records, output_path)
        summary["outputs"][split] = {"path": str(output_path), "records": len(records)}

    prepared_path = args.output_dir / "prepared.parquet"
    write_index_parquet(combined_records, prepared_path)
    summary["outputs"]["prepared"] = {"path": str(prepared_path), "records": len(combined_records)}

    if len(args.splits) > 1 and all(split.startswith("test_") for split in args.splits):
        test_path = args.output_dir / "test.parquet"
        write_index_parquet(combined_records, test_path)
        summary["outputs"]["test"] = {"path": str(test_path), "records": len(combined_records)}

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
