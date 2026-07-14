#!/usr/bin/env python3
"""Run matched EB-ALFRED checkpoint screens and rank candidates."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


MEMCOMPILER_ROOT = Path(__file__).resolve().parents[1]
EMBODIEDBENCH_ROOT = Path(
    os.environ.get("EMBODIEDBENCH_ROOT", MEMCOMPILER_ROOT.parent / "EmbodiedBench")
).expanduser().resolve()


def parse_candidate(value: str) -> Tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("candidate must use LABEL=/path/to/checkpoint.pt")
    label, raw_path = value.split("=", 1)
    label = label.strip()
    if not label or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in label):
        raise argparse.ArgumentTypeError(f"invalid candidate label: {label!r}")
    path = Path(raw_path).expanduser().resolve()
    return label, path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Evaluate multiple view-policy checkpoints on identical EB-ALFRED tasks.",
    )
    parser.add_argument("--candidate", action="append", type=parse_candidate, required=True)
    parser.add_argument("--exp-prefix", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--down-sample-ratio", type=float, default=0.2)
    parser.add_argument("--eval-sets", default="base,common_sense,complex_instruction")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--worker-displays",
        default="1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7",
    )
    parser.add_argument("--model-name", default="Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--n-shots", type=int, default=10)
    parser.add_argument("--resolution", type=int, default=500)
    parser.add_argument("--planner-device", default="cpu")
    parser.add_argument(
        "--planner-text-model-name",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument("--planner-history-steps", type=int, default=2)
    parser.add_argument("--planner-window-summary-channel", default="legacy")
    parser.add_argument("--phi-model-name", default="Qwen3.5-2B")
    parser.add_argument("--phi-api-base", default=os.environ.get("PHI_API_BASE", "http://localhost:8001/v1"))
    parser.add_argument("--progress-reward-coef", type=float, default=0.2)
    return parser.parse_args()


def result_path(model_name: str, exp_name: str) -> Path:
    return (
        MEMCOMPILER_ROOT
        / "running"
        / "eb_alfred"
        / f"{model_name.split('/')[-1]}_{exp_name}"
        / "results"
        / "summary.json"
    )


def run_candidate(args: argparse.Namespace, label: str, checkpoint: Path) -> Dict[str, Any]:
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    exp_name = f"{args.exp_prefix}_{label}"
    summary_path = result_path(args.model_name, exp_name)
    if summary_path.exists():
        raise FileExistsError(
            f"Refusing to merge into an existing evaluation: {summary_path}"
        )
    command = [
        sys.executable,
        "-m",
        "agent_system.environments.env_package.eb_alfred.parallel_eval",
        "--model_name",
        args.model_name,
        "--model_type",
        "remote",
        "--exp_name",
        exp_name,
        "--eval_sets",
        args.eval_sets,
        "--num_workers",
        str(args.num_workers),
        "--down_sample_ratio",
        str(args.down_sample_ratio),
        "--n_shots",
        str(args.n_shots),
        "--resolution",
        str(args.resolution),
        "--env_feedback",
        "1",
        "--planner_checkpoint",
        str(checkpoint),
        "--planner_device",
        args.planner_device,
        "--planner_text_model_name",
        args.planner_text_model_name,
        "--planner_history_steps",
        str(args.planner_history_steps),
        "--planner_window_summary_channel",
        args.planner_window_summary_channel,
        "--save_view_every",
        "1",
        "--use_phi_model",
        "1",
        "--phi_model_name",
        args.phi_model_name,
        "--phi_api_base",
        args.phi_api_base,
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / f"{label}.log"
    environment = os.environ.copy()
    environment["EB_ALFRED_X_DISPLAYS"] = args.worker_displays
    environment["PYTHONPATH"] = os.pathsep.join(
        [
            str(MEMCOMPILER_ROOT),
            str(EMBODIEDBENCH_ROOT),
            environment.get("PYTHONPATH", ""),
        ]
    )
    with log_path.open("w", encoding="utf-8") as log_handle:
        completed = subprocess.run(
            command,
            cwd=MEMCOMPILER_ROOT,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if completed.returncode != 0:
        tail = "\n".join(
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-100:]
        )
        raise RuntimeError(f"Candidate {label} failed with rc={completed.returncode}:\n{tail}")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Candidate {label} produced no summary: {summary_path}")
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    task_success = float(raw.get("task_success", 0.0))
    task_progress = float(raw.get("task_progress", 0.0))
    return {
        "label": label,
        "checkpoint": str(checkpoint),
        "experiment": exp_name,
        "summary_path": str(summary_path),
        "task_success": task_success,
        "task_progress": task_progress,
        "selection_reward": task_success + args.progress_reward_coef * task_progress,
        "invalid_action_ratio": float(raw.get("num_invalid_action_ratio", 0.0)),
        "parse_errors": float(raw.get("num_parse_errors", 0.0)),
        "episodes": int(round(150 * args.down_sample_ratio)),
        "raw_summary": raw,
    }


def ranking_key(result: Dict[str, Any]) -> Tuple[float, float, float, float]:
    return (
        float(result["selection_reward"]),
        float(result["task_success"]),
        -float(result["invalid_action_ratio"]),
        -float(result["parse_errors"]),
    )


def main() -> int:
    args = parse_args()
    args.output_dir = args.output_dir.expanduser().resolve()
    labels = [label for label, _ in args.candidate]
    if len(labels) != len(set(labels)):
        raise ValueError(f"Candidate labels must be unique: {labels}")
    results: List[Dict[str, Any]] = []
    for label, checkpoint in args.candidate:
        print(f"[screen] evaluating {label}: {checkpoint}", flush=True)
        result = run_candidate(args, label, checkpoint)
        results.append(result)
        print(json.dumps({key: value for key, value in result.items() if key != "raw_summary"}, indent=2), flush=True)
    ranked = sorted(results, key=ranking_key, reverse=True)
    report = {
        "selection_rule": (
            "maximize success + 0.2 * progress; then success; then lower "
            "invalid_action_ratio; then lower parse_errors"
        ),
        "down_sample_ratio": args.down_sample_ratio,
        "eval_sets": args.eval_sets,
        "winner": ranked[0]["label"],
        "ranking": [result["label"] for result in ranked],
        "results": results,
    }
    report_path = args.output_dir / "screen_summary.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
