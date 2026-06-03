from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the MemCompiler ALFWorld planner on offline distillation data, then evaluate it in the real ALFWorld environment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--distill-data",
        type=Path,
        default=Path("data/memcompiler/distill_records_alfworld_train500_gpt54_hist4_promptrev2_seed1.pt"),
    )
    parser.add_argument(
        "--reference-path",
        type=Path,
        default=Path("data/memcompiler/reference_policy_alfworld_train500_gpt54_hist4_promptrev2_seed1.jsonl"),
    )
    parser.add_argument(
        "--alfworld-data",
        default="/home/Administrator/.cache/alfworld",
    )
    parser.add_argument("--split", default="eval_in_distribution", choices=["train", "eval_in_distribution", "eval_out_of_distribution"])
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/memcompiler_view_alfworld"))
    parser.add_argument("--planner-checkpoint", type=Path, default=None)

    parser.add_argument("--stage", choices=["d1", "d2", "both"], default="d1")
    parser.add_argument("--feature-mode", choices=["auto", "encoder", "z"], default="auto")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--d-feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--d1-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lambda-cost", type=float, default=0.02)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    parser.add_argument("--max-distill-records", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument("--env-num", type=int, default=16)
    parser.add_argument("--group-n", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--num-cpus-per-worker", type=float, default=0.1)
    parser.add_argument("--ray-num-cpus", type=int, default=None)
    parser.add_argument("--ray-local-mode", action="store_true")

    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--model-name", default="/home/Administrator/models/Qwen3-VL-8B-Instruct")
    parser.add_argument("--api-concurrency", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--mock", action="store_true")

    parser.add_argument("--phi-backend", choices=["none", "qwen", "api", "vllm"], default="vllm")
    parser.add_argument("--qwen-model-path", default="/home/Administrator/models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--phi-api-base", default="http://localhost:8001/v1")
    parser.add_argument("--phi-model-name", default="/home/Administrator/models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--phi-max-new-tokens", type=int, default=256)
    parser.add_argument("--phi-timeout", type=int, default=300)

    parser.add_argument("--recent-trace-steps", type=int, default=4)
    parser.add_argument("--disable-recent-trace", action="store_true")
    parser.add_argument("--save-view-dir", type=Path, default=None)
    parser.add_argument("--save-view-every", type=int, default=1)
    parser.add_argument("--trajectory-out", type=Path, default=Path("results/alfworld_memcompiler_planner_trajectories.jsonl"))
    parser.add_argument("--metrics-out", type=Path, default=Path("results/alfworld_memcompiler_planner_metrics.json"))
    parser.add_argument("--partial-out", type=Path, default=None)
    parser.add_argument("--partial-metrics-out", type=Path, default=None)
    parser.add_argument("--progress-save-every-steps", type=int, default=1)
    parser.add_argument("--save-all", action="store_true")
    parser.add_argument("--print-every", type=int, default=1)
    return parser.parse_args()


def optional_arg(flag: str, value) -> List[str]:
    return [flag, str(value)] if value is not None else []


def run_command(command: List[str], title: str) -> None:
    print(f"\n========== {title} ==========")
    print(" ".join(command))
    subprocess.run(command, check=True)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.trajectory_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    if args.save_view_dir is not None:
        args.save_view_dir.mkdir(parents=True, exist_ok=True)

    train_cmd = [
        sys.executable,
        "scripts/train_memcompiler_view_planner.py",
        "--distill-data",
        str(args.distill_data),
        "--reference-path",
        str(args.reference_path),
        "--stage",
        args.stage,
        "--output-dir",
        str(args.output_dir),
        "--feature-mode",
        args.feature_mode,
        "--d-model",
        str(args.d_model),
        "--n-heads",
        str(args.n_heads),
        "--n-layers",
        str(args.n_layers),
        "--d-feedforward",
        str(args.d_feedforward),
        "--dropout",
        str(args.dropout),
        "--d1-epochs",
        str(args.d1_epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--lambda-cost",
        str(args.lambda_cost),
        "--val-ratio",
        str(args.val_ratio),
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
        "--save-every",
        str(args.save_every),
        "--log-every",
        str(args.log_every),
        "--amp",
        args.amp,
    ]
    train_cmd += optional_arg("--max-distill-records", args.max_distill_records)
    if args.dry_run:
        train_cmd.append("--dry-run")
    run_command(train_cmd, "Train planner (D1 distillation)")
    if args.dry_run:
        return 0

    planner_checkpoint = args.planner_checkpoint or (args.output_dir / "final.pt")

    eval_cmd = [
        sys.executable,
        "scripts/evaluate_memcompiler_planner_alfworld.py",
        "--alfworld-data",
        args.alfworld_data,
        "--split",
        args.split,
        "--env-num",
        str(args.env_num),
        "--group-n",
        str(args.group_n),
        "--max-steps",
        str(args.max_steps),
        "--history-length",
        str(args.history_length),
        "--seed",
        str(args.seed),
        "--num-cpus-per-worker",
        str(args.num_cpus_per_worker),
        "--planner-checkpoint",
        str(planner_checkpoint),
        "--d-model",
        str(args.d_model),
        "--n-heads",
        str(args.n_heads),
        "--n-layers",
        str(args.n_layers),
        "--d-feedforward",
        str(args.d_feedforward),
        "--dropout",
        str(args.dropout),
        "--api-base",
        args.api_base,
        "--model-name",
        args.model_name,
        "--api-concurrency",
        str(args.api_concurrency),
        "--temperature",
        str(args.temperature),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--timeout",
        str(args.timeout),
        "--phi-backend",
        args.phi_backend,
        "--qwen-model-path",
        args.qwen_model_path,
        "--phi-api-base",
        args.phi_api_base,
        "--phi-model-name",
        args.phi_model_name,
        "--phi-max-new-tokens",
        str(args.phi_max_new_tokens),
        "--phi-timeout",
        str(args.phi_timeout),
        "--recent-trace-steps",
        str(args.recent_trace_steps),
        "--save-view-every",
        str(args.save_view_every),
        "--trajectory-out",
        str(args.trajectory_out),
        "--metrics-out",
        str(args.metrics_out),
        "--progress-save-every-steps",
        str(args.progress_save_every_steps),
        "--print-every",
        str(args.print_every),
    ]
    eval_cmd += optional_arg("--ray-num-cpus", args.ray_num_cpus)
    eval_cmd += optional_arg("--save-view-dir", args.save_view_dir)
    eval_cmd += optional_arg("--partial-out", args.partial_out)
    eval_cmd += optional_arg("--partial-metrics-out", args.partial_metrics_out)
    if args.ray_local_mode:
        eval_cmd.append("--ray-local-mode")
    if args.disable_recent_trace:
        eval_cmd.append("--disable-recent-trace")
    if args.save_all:
        eval_cmd.append("--save-all")
    if args.mock:
        eval_cmd.append("--mock")

    run_command(eval_cmd, "Evaluate planner in real ALFWorld")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
