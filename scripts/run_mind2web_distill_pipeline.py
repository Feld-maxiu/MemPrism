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
        description="Prepare offline Mind2Web trajectories, run Step B teacher labeling, and preprocess planner training data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mind2web-data", type=Path, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train"],
        choices=["train", "test_task", "test_website", "test_domain"],
    )
    parser.add_argument(
        "--step",
        choices=["prepare", "B", "preprocess", "prepare+B", "B+preprocess", "prepare+B+preprocess"],
        default="prepare+B",
    )
    parser.add_argument("--trajectory-out", type=Path, default=Path("data/memcompiler/reference_policy_mind2web.jsonl"))
    parser.add_argument("--distill-out", type=Path, default=Path("data/memcompiler/mind2web_distill_records.pt"))
    parser.add_argument("--distill-jsonl", type=Path, default=Path("logs/memcompiler/mind2web_distill_records.jsonl"))
    parser.add_argument("--preprocessed-output-dir", type=Path, default=Path("data/memcompiler/preprocessed"))
    parser.add_argument("--preprocess-prefix", default="mind2web")
    parser.add_argument("--preprocess-dataset-name", default="mind2web")
    parser.add_argument("--teacher-preset", choices=["deepseek", "openai"], default="deepseek")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-steps-per-task", type=int, default=None)
    parser.add_argument("--include-raw-html", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--teacher-temperature", type=float, default=0.0)
    parser.add_argument("--window-summary-channel", choices=["legacy", "action_frequency"], default="action_frequency")
    parser.add_argument("--rebuild-event-features", action="store_true")
    parser.add_argument("--phi-backend", choices=["none", "qwen", "api", "vllm"], default="none")
    parser.add_argument("--qwen-model-path", default=None)
    parser.add_argument("--phi-api-base", default=None)
    parser.add_argument("--phi-model-name", default=None)
    parser.add_argument("--phi-max-new-tokens", type=int, default=1024)
    parser.add_argument("--phi-timeout", type=int, default=300)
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
    selected_steps = set(args.step.split("+"))

    if "prepare" in selected_steps:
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
        run_command(prepare_cmd, "Prepare Mind2Web offline human trajectories as MemCompiler reference JSONL")

    if "B" in selected_steps:
        distill_cmd = [
            sys.executable,
            "scripts/generate_mind2web_teacher_actions.py",
            "--input",
            str(args.trajectory_out),
            "--output",
            str(args.distill_out),
            "--output-jsonl",
            str(args.distill_jsonl),
            "--preset",
            args.teacher_preset,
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
            "--window-summary-channel",
            args.window_summary_channel,
            "--phi-backend",
            args.phi_backend,
            "--phi-max-new-tokens",
            str(args.phi_max_new_tokens),
            "--phi-timeout",
            str(args.phi_timeout),
            "--offline-reference-only",
            "--save-every",
            str(args.save_every),
        ]
        distill_cmd += optional_arg("--qwen-model-path", args.qwen_model_path)
        distill_cmd += optional_arg("--phi-api-base", args.phi_api_base)
        distill_cmd += optional_arg("--phi-model-name", args.phi_model_name)
        distill_cmd += optional_arg("--model", args.model)
        distill_cmd += optional_arg("--base-url", args.base_url)
        distill_cmd += optional_arg("--api-key-env", args.api_key_env)
        distill_cmd += optional_arg("--limit", args.limit)
        if args.resume:
            distill_cmd.append("--resume")
        if args.mock:
            distill_cmd.append("--mock")
        run_command(distill_cmd, "Step B: DeepSeek action-conditioned teacher view generation on Mind2Web offline trajectories")

    if "preprocess" in selected_steps:
        preprocess_cmd = [
            sys.executable,
            "scripts/preprocess_training_data.py",
            "--distill-data",
            str(args.distill_out),
            "--reference-policy",
            str(args.trajectory_out),
            "--output-dir",
            str(args.preprocessed_output_dir),
            "--prefix",
            args.preprocess_prefix,
            "--dataset-name",
            args.preprocess_dataset_name,
            "--no-dpo",
        ]
        if args.rebuild_event_features:
            preprocess_cmd += [
                "--rebuild-event-features",
                "--window-summary-channel",
                args.window_summary_channel,
                "--phi-backend",
                args.phi_backend,
                "--phi-max-new-tokens",
                str(args.phi_max_new_tokens),
                "--phi-timeout",
                str(args.phi_timeout),
            ]
            preprocess_cmd += optional_arg("--qwen-model-path", args.qwen_model_path)
            preprocess_cmd += optional_arg("--phi-api-base", args.phi_api_base)
            preprocess_cmd += optional_arg("--phi-model-name", args.phi_model_name)
        run_command(preprocess_cmd, "Preprocess Mind2Web Step B records into canonical planner training tensors")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
