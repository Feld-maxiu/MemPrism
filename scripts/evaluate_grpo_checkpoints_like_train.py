#!/usr/bin/env python3
"""Evaluate GRPO checkpoints with the exact training-time validation rollout path."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_ALFWORLD_ROOT = REPO_ROOT / "agent_system" / "environments" / "env_package" / "alfworld"
for path in (REPO_ROOT, LOCAL_ALFWORLD_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from agent_system.view_compiler.compiler import OpticCompiler  # noqa: E402
from agent_system.view_planner.encoder import EventWindowSummarizer, MiniLMTextEncoder  # noqa: E402
from scripts.evaluate_gpt_reference_policy_alfworld import write_json, write_jsonl  # noqa: E402
from scripts.train_grpo_planner_alfworld import (  # noqa: E402
    DEFAULT_D1_CHECKPOINT,
    build_model_from_checkpoint,
    final_cleanup,
    jsonable,
    prepare_runtime,
    run_rollout_batch,
    rollout_summary_metrics,
    seed_everything,
    serializable_rollouts,
)


DEFAULT_CHECKPOINT_DIR = Path("checkpoints/planner_alfworld_minilm_v3_cls_w8_d1_grpo_planner_kl02_lr3e6_g16_ent003")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate GRPO planner checkpoints using the same rollout, prompt, parse, "
            "snap, phi, and seed logic as train_grpo_planner_alfworld validation."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--start-iter", type=int, default=71)
    parser.add_argument("--end-iter", type=int, default=79)
    parser.add_argument("--output-root", type=Path, default=Path("results/alfworld_grpo_checkpoint_range_eval"))
    parser.add_argument("--init-checkpoint", type=Path, default=DEFAULT_D1_CHECKPOINT)
    parser.add_argument("--ref-checkpoint", type=Path, default=None)

    parser.add_argument("--alfworld-data", default="~/.cache/alfworld")
    parser.add_argument("--split", default="eval_in_distribution", choices=["train", "eval_in_distribution", "eval_out_of_distribution"])
    parser.add_argument("--val-games", type=int, default=140)
    parser.add_argument("--val-start-game-index", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--train-mode", choices=["head", "encoder_head", "planner"], default="planner")
    parser.add_argument("--rollout-temperature", type=float, default=1.0)
    parser.add_argument("--success-reward", type=float, default=1.0)
    parser.add_argument("--group-mismatch", choices=["error", "skip"], default="error")
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--num-cpus-per-worker", type=float, default=0.1)
    parser.add_argument("--ray-num-cpus", type=int, default=None)
    parser.add_argument("--ray-local-mode", action="store_true")

    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--model-name", default="/home/Administrator/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--api-concurrency", type=int, default=16)
    parser.add_argument("--task-temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--model-ready-timeout", type=float, default=300.0)
    parser.add_argument("--model-ready-interval", type=float, default=2.0)
    parser.add_argument("--allow-unverified-models", action="store_true")
    parser.add_argument("--policy-api-retries", type=int, default=3)
    parser.add_argument("--policy-retry-sleep", type=float, default=2.0)
    parser.add_argument("--policy-invalid-action-retries", type=int, default=2)
    parser.add_argument("--mock", action="store_true")

    parser.add_argument("--phi-backend", choices=["none", "qwen", "api", "vllm"], default="vllm")
    parser.add_argument("--qwen-model-path", default="/home/Administrator/models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--phi-api-base", default="http://localhost:8001/v1")
    parser.add_argument("--phi-model-name", default="/home/Administrator/models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--phi-max-new-tokens", type=int, default=1024)
    parser.add_argument("--phi-timeout", type=int, default=300)

    parser.add_argument("--recent-trace-steps", type=int, default=4)
    parser.add_argument("--window-summary-channel", choices=["legacy", "action_frequency"], default="legacy")
    parser.add_argument("--task-history-format", choices=["verbose", "obs_action"], default="verbose")
    parser.add_argument("--disable-recent-trace", action="store_true")
    parser.add_argument("--vlm-image-max-side", type=int, default=672)
    parser.add_argument("--save-view-dir", type=Path, default=None)
    parser.add_argument("--save-view-every", type=int, default=0)
    parser.add_argument("--save-rollouts", action="store_true")

    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--obs-dim", type=int, default=None)
    parser.add_argument("--goal-dim", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--d-feedforward", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    return parser.parse_args()


def checkpoint_path(checkpoint_dir: Path, iteration: int) -> Path:
    return checkpoint_dir / f"grpo_iter_{int(iteration)}.pt"


def freeze_model(model: torch.nn.Module) -> None:
    model.eval()
    for param in model.parameters():
        param.requires_grad = False


def summary_row(iteration: int, checkpoint: Path, metrics: Mapping[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    episodes = float(metrics.get("val/episodes", 0.0) or 0.0)
    success = float(metrics.get("val/success", 0.0) or 0.0)
    return {
        "iteration": int(iteration),
        "checkpoint": str(checkpoint),
        "split": args.split,
        "val_games": int(args.val_games),
        "val_start_game_index": int(args.val_start_game_index),
        "episodes": episodes,
        "success_rate": success,
        "wins": int(round(success * episodes)),
        "policy_prompt_tokens_per_step_mean": metrics.get("val/policy_prompt_tokens_per_step_mean", 0.0),
        "policy_prompt_tokens_per_call_mean": metrics.get("val/policy_prompt_tokens_per_call_mean", 0.0),
        "policy_prompt_tokens_total": metrics.get("val/policy_prompt_tokens_total", 0.0),
        "policy_prompt_tokens_step_count": metrics.get("val/policy_prompt_tokens_step_count", 0),
        "num_steps_mean": metrics.get("val/num_steps_mean", 0.0),
        "snapped_action_rate": metrics.get("val/snapped_action_rate", 0.0),
        "parse_failed_rate": metrics.get("val/parse_failed_rate", 0.0),
        "argmax_changed_rate": metrics.get("val/argmax_changed_rate", 0.0),
        "rollout_entropy": metrics.get("val/rollout_entropy", 0.0),
    }


def write_summary(path: Path, rows: List[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    if args.start_iter > args.end_iter:
        raise ValueError("--start-iter must be <= --end-iter")
    if int(args.val_games) <= 0:
        raise ValueError("--val-games must be > 0 to match training validation semantics")

    seed_everything(args.seed)
    device = torch.device(args.device)
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.save_view_dir is not None:
        args.save_view_dir.mkdir(parents=True, exist_ok=True)

    ref_checkpoint = Path(args.ref_checkpoint) if args.ref_checkpoint is not None else Path(args.init_checkpoint)
    ref_args = copy.copy(args)
    ref_model = build_model_from_checkpoint(ref_checkpoint, device, ref_args)
    freeze_model(ref_model)

    compiler = OpticCompiler()
    summarizer = EventWindowSummarizer(window_size=8, output_dim=128, channel=args.window_summary_channel)
    text_encoder = MiniLMTextEncoder()

    client = None
    executor = None
    rows: List[Dict[str, Any]] = []
    summary_path = args.output_root / f"summary_train_like_{args.split}_{args.start_iter}_{args.end_iter}.jsonl"

    try:
        client, phi_annotator, phi_enabled, executor = prepare_runtime(args)
        for iteration in range(args.start_iter, args.end_iter + 1):
            ckpt = checkpoint_path(args.checkpoint_dir, iteration)
            if not ckpt.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt}")

            print(f"[eval-train-like] grpo_iter_{iteration}.pt")
            model_args = copy.copy(args)
            model = build_model_from_checkpoint(ckpt, device, model_args)
            freeze_model(model)

            trajectories = run_rollout_batch(
                args,
                model,
                ref_model,
                client,
                compiler,
                summarizer,
                text_encoder,
                device,
                iteration=iteration,
                split=args.split,
                samples=args.val_games,
                group_size=1,
                greedy_planner=True,
                seed=args.seed + 100000 + iteration,
                start_game_index=args.val_start_game_index,
                run_full_split=True,
                phi_annotator=phi_annotator,
                phi_enabled=phi_enabled,
                executor=executor,
            )
            metrics: Dict[str, Any] = {
                "iteration": int(iteration),
                "checkpoint": str(ckpt),
                "train_like_validation": True,
                "split": args.split,
                "val_games": int(args.val_games),
                "val_start_game_index": int(args.val_start_game_index),
                "seed": int(args.seed + 100000 + iteration),
                "run_full_split": True,
                **rollout_summary_metrics(trajectories, "val"),
            }
            row = summary_row(iteration, ckpt, metrics, args)
            rows.append(row)

            run_dir = args.output_root / f"grpo_iter_{iteration}"
            run_dir.mkdir(parents=True, exist_ok=True)
            write_json(run_dir / "metrics.json", jsonable(metrics))
            if args.save_rollouts:
                write_jsonl(run_dir / "trajectories.jsonl", serializable_rollouts(trajectories))
            write_summary(summary_path, rows)
            print(json.dumps(row, ensure_ascii=False))
        if rows:
            best = max(rows, key=lambda r: (float(r.get("success_rate", 0.0) or 0.0), -float(r.get("policy_prompt_tokens_per_step_mean", 0.0) or 0.0)))
            print("best:", json.dumps(best, ensure_ascii=False))
        print(f"[eval-train-like] summary saved to {summary_path}")
        return 0
    finally:
        final_cleanup(executor)


if __name__ == "__main__":
    raise SystemExit(main())
