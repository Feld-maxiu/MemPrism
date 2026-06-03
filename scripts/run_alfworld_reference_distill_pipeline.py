#!/usr/bin/env python3
"""Run ALFWorld reference-policy rollout, report success, then make D1 labels.

This is the one-command pipeline for:

Step A. Roll out an LLM reference policy in ALFWorld and save trajectories plus
        success-rate metrics.
Step B. Use those reference trajectories/actions to ask the strong view teacher
        for minimum-sufficient view distributions and save distillation data.

The target VLM is not trained here and no PPO rollout is performed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step A reference rollout/eval and Step B view-teacher labeling for ALFWorld.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--alfworld-data", default=None)
    parser.add_argument("--split", default="eval_in_distribution", choices=["train", "eval_in_distribution", "eval_out_of_distribution"])
    parser.add_argument("--env-num", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-cpus-per-worker", type=float, default=0.1)
    parser.add_argument("--ray-num-cpus", type=int, default=None)
    parser.add_argument("--ray-local-mode", action="store_true")

    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.4"))
    parser.add_argument("--reference-model", default=None, help="Model for Step A reference rollout. Defaults to --model.")
    parser.add_argument("--teacher-model", default=None, help="Model for Step B view-teacher labeling. Defaults to --model.")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var name holding the API key for both Step A and Step B.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--teacher-temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--api-concurrency", type=int, default=32)
    parser.add_argument("--teacher-api-concurrency", type=int, default=8)

    parser.add_argument("--trajectory-out", type=Path, default=Path("data/memcompiler/reference_policy_alfworld_eval.jsonl"))
    parser.add_argument("--metrics-out", type=Path, default=Path("logs/memcompiler/reference_policy_alfworld_eval_metrics.json"))
    parser.add_argument("--partial-out", type=Path, default=None)
    parser.add_argument("--partial-metrics-out", type=Path, default=None)
    parser.add_argument("--progress-save-every-steps", type=int, default=1)
    parser.add_argument("--distill-out", type=Path, default=Path("data/memcompiler/distill_records.pt"))
    parser.add_argument("--distill-jsonl", type=Path, default=Path("logs/memcompiler/distill_records.jsonl"))
    parser.add_argument("--save-all-trajectories", action="store_true", help="Use all trajectories for Step B; default uses successful trajectories only.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--target-vlm-spec", default='{"model":"target_vlm","frozen":true}')
    parser.add_argument("--distill-limit", type=int, default=None)
    parser.add_argument("--decision-stride", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-api-preflight", action="store_true")
    parser.add_argument("--api-preflight-only", action="store_true", help="Only check Step A API/model/base-url, then exit.")

    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="memcompiler-view")
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-mode", default="online")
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
    reference_model = args.reference_model or args.model
    teacher_model = args.teacher_model or args.model
    eval_run_name = args.wandb_run_name or "llm-reference-alfworld-stepA"

    eval_cmd = [
        sys.executable,
        "scripts/evaluate_gpt_reference_policy_alfworld.py",
        "--split",
        args.split,
        "--env-num",
        str(args.env_num),
        "--max-steps",
        str(args.max_steps),
        "--history-length",
        str(args.history_length),
        "--seed",
        str(args.seed),
        "--num-cpus-per-worker",
        str(args.num_cpus_per_worker),
        "--model",
        reference_model,
        "--api-key-env",
        args.api_key_env,
        "--temperature",
        str(args.temperature),
        "--timeout",
        str(args.timeout),
        "--max-retries",
        str(args.max_retries),
        "--retry-sleep",
        str(args.retry_sleep),
        "--api-concurrency",
        str(args.api_concurrency),
        "--trajectory-out",
        str(args.trajectory_out),
        "--metrics-out",
        str(args.metrics_out),
        "--wandb-mode",
        args.wandb_mode,
        "--progress-save-every-steps",
        str(args.progress_save_every_steps),
    ]
    eval_cmd += optional_arg("--alfworld-data", args.alfworld_data)
    eval_cmd += optional_arg("--base-url", args.base_url)
    eval_cmd += optional_arg("--ray-num-cpus", args.ray_num_cpus)
    eval_cmd += optional_arg("--partial-out", args.partial_out)
    eval_cmd += optional_arg("--partial-metrics-out", args.partial_metrics_out)
    if args.ray_local_mode:
        eval_cmd.append("--ray-local-mode")
    if args.skip_api_preflight:
        eval_cmd.append("--skip-api-preflight")
    if args.api_preflight_only:
        eval_cmd.append("--api-preflight-only")
    if args.save_all_trajectories:
        eval_cmd.append("--save-all")
    if args.wandb:
        eval_cmd += [
            "--wandb",
            "--wandb-project",
            args.wandb_project,
            "--wandb-run-name",
            eval_run_name,
        ]
    if args.mock:
        eval_cmd.append("--mock")

    run_command(eval_cmd, "Step A: LLM reference rollout and ALFWorld success-rate eval")
    if args.api_preflight_only:
        return 0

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
        teacher_model,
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
        str(args.teacher_api_concurrency),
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
    distill_cmd += optional_arg("--limit", args.distill_limit)
    if args.resume:
        distill_cmd.append("--resume")
    if args.mock:
        distill_cmd.append("--mock")

    run_command(distill_cmd, "Step B: action-conditioned minimum-sufficient view teacher")

    if args.metrics_out.exists():
        with args.metrics_out.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        print("\n========== Summary ==========")
        print(
            json.dumps(
                {
                    "reference_policy_success_rate": metrics.get("success_rate"),
                    "episodes": metrics.get("episodes"),
                    "done_rate": metrics.get("done_rate"),
                    "valid_tag_rate": metrics.get("valid_tag_rate"),
                    "dataset_name": metrics.get("dataset_name", args.trajectory_out.stem),
                    "reference_model": reference_model,
                    "teacher_model": teacher_model,
                    "trajectory_out": str(args.trajectory_out),
                    "distill_out": str(args.distill_out),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
