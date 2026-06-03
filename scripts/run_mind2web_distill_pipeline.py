#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Mind2Web reference trajectories and run Step B view-teacher distillation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mind2web-data", type=Path, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train"],
        choices=["train", "test_task", "test_website", "test_domain"],
    )
    parser.add_argument("--step", choices=["prepare", "B", "prepare+B"], default="prepare+B")
    parser.add_argument("--trajectory-out", type=Path, default=Path("data/memcompiler/reference_policy_mind2web.jsonl"))
    parser.add_argument("--distill-out", type=Path, default=Path("data/memcompiler/mind2web_distill_records.pt"))
    parser.add_argument("--distill-jsonl", type=Path, default=Path("logs/memcompiler/mind2web_distill_records.jsonl"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-steps-per-task", type=int, default=None)
    parser.add_argument("--include-raw-html", action="store_true")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.4"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--teacher-temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--api-concurrency", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--decision-stride", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--target-vlm-spec", default='{"model":"target_vlm","frozen":true}')
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


def optional_arg(flag: str, value) -> List[str]:
    return [flag, str(value)] if value is not None else []


def run_command(command: List[str], title: str) -> None:
    print(f"\n========== {title} ==========")
    print(" ".join(command))
    subprocess.run(command, check=True)


def main() -> int:
    args = parse_args()

    if args.step in {"prepare", "prepare+B"}:
        prepare_cmd = [
            sys.executable,
            "scripts/prepare_mind2web_reference_trajectories.py",
            "--mind2web-data",
            str(args.mind2web_data),
            "--output",
            str(args.trajectory_out),
            "--start-index",
            str(args.start_index),
        ]
        prepare_cmd += ["--splits", *args.splits]
        prepare_cmd += optional_arg("--limit", args.limit)
        prepare_cmd += optional_arg("--max-steps-per-task", args.max_steps_per_task)
        if args.include_raw_html:
            prepare_cmd.append("--include-raw-html")
        run_command(prepare_cmd, "Prepare Mind2Web human trajectories as MemCompiler reference JSONL")

    if args.step in {"B", "prepare+B"}:
        distill_cmd = [
            sys.executable,
            "scripts/generate_memcompiler_distill_data.py",
            "--input",
            str(args.trajectory_out),
            "--output",
            str(args.distill_out),
            "--output-jsonl",
            str(args.distill_jsonl),
            "--model",
            args.model,
            "--api-key-env",
            args.api_key_env,
            "--temperature",
            str(args.temperature),
            "--teacher-temperature",
            str(args.teacher_temperature),
            "--timeout",
            str(args.timeout),
            "--max-retries",
            str(args.max_retries),
            "--retry-sleep",
            str(args.retry_sleep),
            "--api-concurrency",
            str(args.api_concurrency),
            "--top-k",
            str(args.top_k),
            "--target-vlm-spec",
            args.target_vlm_spec,
            "--decision-stride",
            str(args.decision_stride),
            "--use-trajectory-actions-as-reference",
            "--prefer-existing-reference",
            "--save-every",
            str(args.save_every),
        ]
        distill_cmd += optional_arg("--base-url", args.base_url)
        distill_cmd += optional_arg("--limit", args.limit)
        if args.resume:
            distill_cmd.append("--resume")
        if args.mock:
            distill_cmd.append("--mock")
        run_command(distill_cmd, "Step B: action-conditioned minimum-sufficient view teacher on Mind2Web")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
