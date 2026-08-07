#!/usr/bin/env python3
"""Grouped GRPO training for MemPrism views on official ALFRED tasks.

This is intentionally independent from the working ALFWorld trainer.  The
official ALFRED train split supplies grouped stochastic rollouts, while the
existing EB-ALFRED benchmark remains the deterministic validation path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


MEMPRISM_ROOT = Path(__file__).resolve().parents[1]
# Internal compatibility alias retained for existing worker/config code.
MEMCOMPILER_ROOT = MEMPRISM_ROOT
WORKSPACE_ROOT = MEMPRISM_ROOT.parent
EMBODIEDBENCH_ROOT = Path(
    os.environ.get("EMBODIEDBENCH_ROOT", WORKSPACE_ROOT / "EmbodiedBench")
).expanduser().resolve()
for _path in (MEMCOMPILER_ROOT, EMBODIEDBENCH_ROOT):
    _text = str(_path)
    if _text not in sys.path:
        sys.path.insert(0, _text)

from agent_system.environments.env_package.eb_alfred.evaluator import (  # noqa: E402
    EB_AlfredEvaluator,
    build_text_observation,
)
from agent_system.environments.env_package.eb_alfred.grpo_training import (  # noqa: E402
    OfficialAlfredTaskDataset,
    OfficialAlfredTrainEnv,
    SamplingMemPrismVLMPlanner,
)
from agent_system.environments.env_package.eb_alfred.config.system_prompts import (  # noqa: E402
    alfred_system_prompt,
)
from agent_system.view_compiler.view_types import ALL_VIEW_ACTIONS  # noqa: E402
from agent_system.view_planner.training.joint_trainer import (  # noqa: E402
    action_index_to_axes,
)
from scripts.train_memcompiler_view_planner import (  # noqa: E402
    ViewPolicyModel,
    amp_context,
    load_checkpoint,
    load_torch,
    make_grad_scaler,
    save_checkpoint,
)


DEFAULT_INIT_CHECKPOINT = (
    Path(os.environ["ALFRED_INIT_CHECKPOINT"]).expanduser().resolve()
    if os.environ.get("ALFRED_INIT_CHECKPOINT")
    else MEMCOMPILER_ROOT / "artifacts" / "alfred" / "initialization" / "final.pt"
)
DEFAULT_ALFRED_ROOT = WORKSPACE_ROOT / "alfred"
DEFAULT_TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL_NAME = "Qwen2.5-VL-7B-Instruct"
DEFAULT_PHI_MODEL = "Qwen3.5-2B"
WORKER_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)


@dataclass
class TrajectoryRecord:
    trajectory_id: str
    group_id: int
    group_slot: int
    split_index: int
    task: str
    repeat_idx: int
    instruction: str
    seed: int
    policy_steps: List[Dict[str, Any]] = field(default_factory=list)
    task_success: float = 0.0
    task_progress: float = 0.0
    reward: float = 0.0
    advantage: float = 0.0
    env_steps: int = 0
    planner_attempts: int = 0
    invalid_actions: int = 0
    parse_errors: int = 0
    finished: bool = False
    error: str = ""

    def public_dict(self) -> Dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "group_id": self.group_id,
            "group_slot": self.group_slot,
            "split_index": self.split_index,
            "task": self.task,
            "repeat_idx": self.repeat_idx,
            "instruction": self.instruction,
            "seed": self.seed,
            "task_success": self.task_success,
            "task_progress": self.task_progress,
            "reward": self.reward,
            "advantage": self.advantage,
            "env_steps": self.env_steps,
            "planner_attempts": self.planner_attempts,
            "policy_decisions": len(self.policy_steps),
            "invalid_actions": self.invalid_actions,
            "parse_errors": self.parse_errors,
            "finished": self.finished,
            "error": self.error,
            "view_actions": [
                int(step["action_idx"]) for step in self.policy_steps
            ],
        }


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _set_worker_thread_env(
    env: MutableMapping[str, str],
    thread_count: int,
) -> None:
    if thread_count < 1:
        raise ValueError("worker thread count must be positive")
    value = str(thread_count)
    for name in WORKER_THREAD_ENV_VARS:
        env[name] = value


def _configure_worker_torch_threads(thread_count: int) -> None:
    _set_worker_thread_env(os.environ, thread_count)
    torch.set_num_threads(thread_count)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() != 1:
            raise


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(jsonable(row), ensure_ascii=False) + "\n")


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(jsonable(payload), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _capture_rng_state() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])


def _worker_progress_path(output_file: Path) -> Path:
    return output_file.with_suffix(".progress.json")


def _record_matches_job(record: TrajectoryRecord, job: Mapping[str, Any]) -> bool:
    return (
        record.trajectory_id == str(job["trajectory_id"])
        and record.group_id == int(job["group_id"])
        and record.group_slot == int(job["group_slot"])
        and record.split_index == int(job["split_index"])
        and record.seed == int(job["seed"])
    )


def _load_worker_records(
    output_file: Path,
    jobs: Sequence[Mapping[str, Any]],
    worker_id: int,
    rollout_fingerprint: str,
) -> Tuple[List[TrajectoryRecord], bool]:
    if not output_file.is_file():
        return [], False
    try:
        payload = load_torch(output_file)
    except Exception:
        return [], False
    if not isinstance(payload, Mapping):
        return [], False
    if int(payload.get("worker_id", -1)) != int(worker_id):
        return [], False
    if str(payload.get("rollout_fingerprint", "")) != rollout_fingerprint:
        return [], False

    jobs_by_id = {str(job["trajectory_id"]): job for job in jobs}
    records_by_id: Dict[str, TrajectoryRecord] = {}
    for row in payload.get("trajectories", []):
        if not isinstance(row, Mapping):
            return [], False
        try:
            record = TrajectoryRecord(**dict(row))
        except (TypeError, ValueError):
            return [], False
        job = jobs_by_id.get(record.trajectory_id)
        if job is None or not _record_matches_job(record, job):
            return [], False
        records_by_id[record.trajectory_id] = record

    ordered = [
        records_by_id[str(job["trajectory_id"])]
        for job in jobs
        if str(job["trajectory_id"]) in records_by_id
    ]
    complete = bool(payload.get("complete", False)) and len(ordered) == len(jobs)
    return ordered, complete


def _persist_worker_records(
    output_file: Path,
    jobs: Sequence[Mapping[str, Any]],
    worker_id: int,
    rollout_fingerprint: str,
    records: Sequence[TrajectoryRecord],
    complete: bool,
) -> None:
    _atomic_torch_save(
        output_file,
        {
            "worker_id": int(worker_id),
            "rollout_fingerprint": rollout_fingerprint,
            "job_ids": [str(job["trajectory_id"]) for job in jobs],
            "complete": bool(complete),
            "trajectories": [record.__dict__ for record in records],
        },
    )


def _write_worker_progress(
    output_file: Path,
    *,
    revision: int,
    worker_id: int,
    status: str,
    completed: int,
    total: int,
    active_trajectory_id: str = "",
    last_trajectory_id: str = "",
) -> None:
    _atomic_json_write(
        _worker_progress_path(output_file),
        {
            "revision": int(revision),
            "worker_id": int(worker_id),
            "status": status,
            "completed": int(completed),
            "total": int(total),
            "active_trajectory_id": active_trajectory_id,
            "last_trajectory_id": last_trajectory_id,
            "updated_at": time.time(),
        },
    )


def _read_worker_progress(path: Path) -> Tuple[int, int, int, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return -1, 0, 0, ""
    return (
        int(payload.get("revision", -1)),
        int(payload.get("completed", 0)),
        int(payload.get("total", 0)),
        str(payload.get("active_trajectory_id", "")),
    )


def _worker_timeout_reason(
    *,
    now: float,
    started_at: float,
    last_progress_at: float,
    hard_timeout_seconds: float,
    stall_timeout_seconds: float,
    completed: int,
    total: int,
) -> str:
    if hard_timeout_seconds > 0 and now - started_at >= hard_timeout_seconds:
        return f"timed out after {hard_timeout_seconds:g}s at {completed}/{total}"
    if now - last_progress_at >= stall_timeout_seconds:
        return f"stalled for {stall_timeout_seconds:g}s at {completed}/{total}"
    return ""

class WandbLogger:
    def __init__(self, args: argparse.Namespace) -> None:
        self.run = None
        if not args.wandb:
            return
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError(
                "--wandb was requested but wandb is not installed in the "
                "training environment"
            ) from exc
        self.run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            mode=args.wandb_mode,
            tags=args.wandb_tags,
            config=jsonable(vars(args)),
            id=os.environ.get("WANDB_RUN_ID") or None,
            resume=os.environ.get("WANDB_RESUME", "allow"),
        )
        self.run.define_metric("iteration")
        self.run.define_metric("*", step_metric="iteration")

    def log(self, metrics: Mapping[str, Any], step: int) -> None:
        if self.run is None:
            return
        clean = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float, np.number))
            and math.isfinite(float(value))
        }
        clean["iteration"] = float(step)
        if clean:
            self.run.log(clean)

    def log_rollout_progress(
        self,
        iteration: int,
        completed: int,
        total: int,
        active_workers: int,
    ) -> None:
        if self.run is None:
            return
        self.run.log({
            "iteration": float(iteration),
            "rollout/completed": float(completed),
            "rollout/total": float(total),
            "rollout/fraction": float(completed / max(total, 1)),
            "rollout/active_workers": float(active_workers),
            "runtime/heartbeat": float(time.time()),
        })

    def finish(self, exit_code: int = 0) -> None:
        if self.run is not None:
            self.run.finish(exit_code=exit_code)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the MemPrism view planner with grouped GRPO on official ALFRED.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--alfred-root", type=Path, default=DEFAULT_ALFRED_ROOT)
    parser.add_argument("--alfred-data-root", type=Path, default=None)
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--validate-data-only", action="store_true")
    parser.add_argument("--validate-records", type=int, default=10)

    parser.add_argument("--init-checkpoint", type=Path, default=DEFAULT_INIT_CHECKPOINT)
    parser.add_argument("--ref-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--start-iteration", type=int, default=None)
    parser.add_argument("--no-resume-optimizer", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MEMCOMPILER_ROOT / "outputs" / "alfred" / "grpo",
    )
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--tasks-per-iteration", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--worker-displays", default="1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7")
    parser.add_argument(
        "--worker-torch-threads",
        type=int,
        default=1,
        help="Torch/OMP/MKL/OpenBLAS threads available to each rollout worker.",
    )
    parser.add_argument(
        "--worker-timeout-seconds",
        type=float,
        default=0.0,
        help="Maximum total wall time for one rollout worker; 0 disables the hard limit.",
    )
    parser.add_argument(
        "--worker-stall-timeout-seconds",
        type=float,
        default=2700.0,
        help="Maximum time without persisted rollout progress before terminating a worker.",
    )
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-planner-attempts", type=int, default=60)
    parser.add_argument("--progress-reward-coef", type=float, default=0.2)

    parser.add_argument("--train-mode", choices=["head", "encoder_head", "planner"], default="planner")
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--update-epochs", type=int, default=1)
    parser.add_argument("--update-batch-size", type=int, default=512)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--advantage-eps", type=float, default=1e-8)
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    parser.add_argument("--lr-schedule", choices=["none", "cosine"], default="none")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--rollout-temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda:2" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--n-shots", type=int, default=10)
    parser.add_argument("--resolution", type=int, default=500)
    parser.add_argument("--planner-device", default="cpu")
    parser.add_argument("--planner-text-model-name", default=DEFAULT_TEXT_MODEL)
    parser.add_argument("--planner-history-steps", type=int, default=2)
    parser.add_argument("--planner-window-summary-channel", default="legacy")
    parser.add_argument("--save-view-every", type=int, default=1)
    parser.add_argument("--use-phi-model", type=int, default=1)
    parser.add_argument("--phi-model-name", default=DEFAULT_PHI_MODEL)
    parser.add_argument("--phi-api-base", default=os.environ.get("PHI_API_BASE", "http://localhost:8001/v1"))

    parser.add_argument("--val-every", type=int, default=10)
    parser.add_argument("--val-sets", default="base,common_sense,complex_instruction")
    parser.add_argument("--val-workers", type=int, default=8)
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--save-rollouts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--print-every", type=int, default=1)

    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="memprism-alfred-grpo")
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--wandb-run-name", default=os.environ.get("WANDB_NAME"))
    parser.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", "online"))
    parser.add_argument("--wandb-tags", nargs="*", default=["alfred", "grpo", "memprism"])

    parser.add_argument("--worker-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-id", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--worker-jobs-file", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--rollout-checkpoint", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--rollout-fingerprint", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    args.alfred_root = args.alfred_root.expanduser().resolve()
    if args.alfred_data_root is None:
        args.alfred_data_root = args.alfred_root / "data" / "json_2.1.0"
    args.alfred_data_root = args.alfred_data_root.expanduser().resolve()
    if args.split_file is None:
        args.split_file = args.alfred_root / "data" / "splits" / "oct21.json"
    args.split_file = args.split_file.expanduser().resolve()
    args.init_checkpoint = args.init_checkpoint.expanduser().resolve()
    args.ref_checkpoint = (
        args.ref_checkpoint.expanduser().resolve()
        if args.ref_checkpoint is not None
        else args.init_checkpoint
    )
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.resume_checkpoint is not None:
        args.resume_checkpoint = args.resume_checkpoint.expanduser().resolve()
    if args.rollout_checkpoint is not None:
        args.rollout_checkpoint = args.rollout_checkpoint.expanduser().resolve()
    if args.wandb_run_name is None:
        args.wandb_run_name = f"alfred-grpo-g{args.group_size}-{time.strftime('%Y%m%d-%H%M%S')}"
    if args.worker_timeout_seconds < 0:
        parser.error("--worker-timeout-seconds must be non-negative")
    if args.worker_stall_timeout_seconds <= 0:
        parser.error("--worker-stall-timeout-seconds must be positive")
    if args.worker_torch_threads < 1:
        parser.error("--worker-torch-threads must be positive")
    return args


def checkpoint_config(path: Path) -> Dict[str, Any]:
    checkpoint = load_torch(path)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    config = dict(checkpoint.get("config", {}) or {})
    defaults = {
        "d_model": 512,
        "obs_dim": 384,
        "goal_dim": 384,
        "n_heads": 8,
        "n_layers": 4,
        "d_feedforward": 1024,
        "dropout": 0.1,
    }
    for key, value in defaults.items():
        config.setdefault(key, value)
    return config


def build_model(path: Path, device: torch.device) -> ViewPolicyModel:
    config = checkpoint_config(path)
    model = ViewPolicyModel(
        d_model=int(config["d_model"]),
        obs_dim=int(config["obs_dim"]),
        goal_dim=int(config["goal_dim"]),
        n_heads=int(config["n_heads"]),
        n_layers=int(config["n_layers"]),
        d_feedforward=int(config["d_feedforward"]),
        dropout=float(config["dropout"]),
    )
    load_checkpoint(path, model)
    model.to(device)
    return model


def set_trainable_parameters(model: nn.Module, train_mode: str) -> List[nn.Parameter]:
    for parameter in model.parameters():
        parameter.requires_grad = False
    if train_mode == "head":
        modules = [model.planner.head_action]
    elif train_mode == "encoder_head":
        modules = [model.encoder, model.planner.head_action]
    elif train_mode == "planner":
        modules = [model.planner]
    else:
        raise ValueError(f"Unsupported train mode: {train_mode}")
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True
    if hasattr(model.planner, "entity_hint_head"):
        for parameter in model.planner.entity_hint_head.parameters():
            parameter.requires_grad = False
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def trajectory_reward(task_success: float, task_progress: float, progress_coef: float) -> float:
    return float(task_success) + float(progress_coef) * float(task_progress)


def compute_group_advantages(rewards: Sequence[float], eps: float = 1e-8) -> List[float]:
    if not rewards:
        return []
    values = torch.tensor([float(value) for value in rewards], dtype=torch.float32)
    if torch.allclose(values, values[:1], atol=eps, rtol=0.0):
        return [0.0] * len(rewards)
    std = values.std(unbiased=False)
    if float(std.item()) <= eps:
        return [0.0] * len(rewards)
    return ((values - values.mean()) / (std + eps)).tolist()


def apply_group_advantages(
    trajectories: Sequence[TrajectoryRecord],
    eps: float,
    expected_group_size: Optional[int] = None,
) -> Dict[str, float]:
    groups: Dict[int, List[TrajectoryRecord]] = defaultdict(list)
    for trajectory in trajectories:
        groups[int(trajectory.group_id)].append(trajectory)
    mixed = 0
    invalid = 0
    nonzero = 0
    reward_stds: List[float] = []
    for group in groups.values():
        rewards = [item.reward for item in group]
        reward_std = float(np.std(rewards)) if rewards else 0.0
        reward_stds.append(reward_std)
        group_invalid = (
            any(bool(item.error) for item in group)
            or (
                expected_group_size is not None
                and len(group) != int(expected_group_size)
            )
        )
        if group_invalid:
            invalid += 1
            for trajectory in group:
                trajectory.advantage = 0.0
            continue
        mixed += int(reward_std > eps)
        advantages = compute_group_advantages(rewards, eps=eps)
        for trajectory, advantage in zip(group, advantages):
            trajectory.advantage = float(advantage)
            nonzero += int(abs(float(advantage)) > eps)
    return {
        "train/groups": float(len(groups)),
        "train/mixed_groups": float(mixed),
        "train/invalid_groups": float(invalid),
        "train/constant_groups": float(len(groups) - mixed - invalid),
        "train/constant_group_rate": float((len(groups) - mixed - invalid) / max(len(groups), 1)),
        "train/group_reward_std": float(np.mean(reward_stds)) if reward_stds else 0.0,
        "train/nonzero_advantage_rate": float(nonzero / max(len(trajectories), 1)),
    }


def empirical_distribution_metrics(indices: Sequence[int], prefix: str) -> Dict[str, float]:
    if not indices:
        return {}
    counts = Counter(int(index) for index in indices)
    total = float(len(indices))
    probabilities = np.asarray([count / total for count in counts.values()], dtype=np.float64)
    entropy = float(-(probabilities * np.log(np.clip(probabilities, 1e-12, None))).sum())
    sorted_probs = sorted(probabilities.tolist(), reverse=True)
    idx_tensor = torch.tensor(list(map(int, indices)), dtype=torch.long)
    tau, sigma, gamma = action_index_to_axes(idx_tensor)
    metrics = {
        f"{prefix}/unique_actions": float(len(counts)),
        f"{prefix}/joint_empirical_entropy": entropy,
        f"{prefix}/joint_effective_actions": float(math.exp(entropy)),
        f"{prefix}/top1_share": float(sum(sorted_probs[:1])),
        f"{prefix}/top2_share": float(sum(sorted_probs[:2])),
    }
    for name, values, classes in (("tau", tau, 4), ("sigma", sigma, 12), ("gamma", gamma, 3)):
        axis_counts = torch.bincount(values, minlength=classes).to(torch.float64)
        axis_probs = axis_counts / axis_counts.sum().clamp_min(1.0)
        axis_entropy = float(
            -(axis_probs * axis_probs.clamp_min(1e-12).log()).sum().item()
        )
        metrics[f"{prefix}/{name}_entropy"] = axis_entropy
        metrics[f"{prefix}/{name}_effective"] = float(math.exp(axis_entropy))
        for axis_index, probability in enumerate(axis_probs.tolist()):
            metrics[f"{prefix}/{name}_{axis_index}"] = float(probability)
    return metrics


def grpo_loss(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    action_indices: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    temperatures: torch.Tensor,
    clip_eps: float,
    kl_coef: float,
    entropy_coef: float,
    trajectory_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    scales = temperatures.to(logits.device, logits.dtype).view(-1, 1).clamp_min(1e-6)
    theta_log_probs = F.log_softmax(logits / scales, dim=-1)
    theta_probs = theta_log_probs.exp()
    ref_log_probs = F.log_softmax(ref_logits / scales, dim=-1)
    ref_probs = ref_log_probs.exp()
    action_indices = action_indices.to(logits.device, torch.long)
    old_logprobs = old_logprobs.to(logits.device, logits.dtype)
    advantages = advantages.to(logits.device, logits.dtype)

    selected = theta_log_probs.gather(-1, action_indices.view(-1, 1)).squeeze(-1)
    ratio = torch.exp(selected - old_logprobs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    policy_loss_steps = -torch.minimum(unclipped, clipped)
    reverse_kl_steps = (ref_probs * (ref_log_probs - theta_log_probs)).sum(dim=-1)
    forward_kl_steps = (theta_probs * (theta_log_probs - ref_log_probs)).sum(dim=-1)
    entropy_steps = -(theta_probs * theta_log_probs).sum(dim=-1)
    clip_steps = ((ratio.detach() - 1.0).abs() > clip_eps).to(logits.dtype)

    def reduce_values(values: torch.Tensor) -> torch.Tensor:
        if trajectory_indices is None:
            return values.mean()
        indices = trajectory_indices.to(values.device, torch.long)
        if indices.numel() != values.numel():
            raise ValueError(
                "trajectory_indices must have one entry per policy step: "
                f"got {indices.numel()} indices for {values.numel()} steps"
            )
        unique = torch.unique(indices, sorted=True)
        if unique.numel() == 0:
            raise ValueError("trajectory_indices cannot be empty")
        return torch.stack([values[indices == index].mean() for index in unique]).mean()

    policy_loss = reduce_values(policy_loss_steps)
    reverse_kl = reduce_values(reverse_kl_steps)
    forward_kl = reduce_values(forward_kl_steps)
    entropy = reduce_values(entropy_steps)
    ratio_mean = reduce_values(ratio.detach())
    clip_fraction = reduce_values(clip_steps)
    total = policy_loss + kl_coef * reverse_kl - entropy_coef * entropy
    return total, {
        "total_loss": float(total.detach().item()),
        "policy_loss": float(policy_loss.detach().item()),
        "reverse_kl_to_ref": float(reverse_kl.detach().item()),
        "forward_kl_to_ref": float(forward_kl.detach().item()),
        "entropy": float(entropy.detach().item()),
        "ratio_mean": float(ratio_mean.item()),
        "clip_fraction": float(clip_fraction.item()),
    }

def flatten_policy_steps(
    trajectories: Sequence[TrajectoryRecord],
) -> List[Tuple[Dict[str, Any], float]]:
    return [
        (step, trajectory.advantage)
        for trajectory in trajectories
        for step in trajectory.policy_steps
    ]


def pack_policy_trajectories(
    trajectories: Sequence[TrajectoryRecord],
    max_steps: int,
) -> List[List[TrajectoryRecord]]:
    """Pack complete trajectories without ever splitting one across batches."""
    limit = max(1, int(max_steps))
    packs: List[List[TrajectoryRecord]] = []
    current: List[TrajectoryRecord] = []
    current_steps = 0
    for trajectory in trajectories:
        trajectory_steps = len(trajectory.policy_steps)
        if trajectory_steps <= 0:
            continue
        if current and current_steps + trajectory_steps > limit:
            packs.append(current)
            current = []
            current_steps = 0
        current.append(trajectory)
        current_steps += trajectory_steps
        if current_steps >= limit:
            packs.append(current)
            current = []
            current_steps = 0
    if current:
        packs.append(current)
    return packs


def update_model_from_rollouts(
    model: ViewPolicyModel,
    ref_model: ViewPolicyModel,
    trajectories: Sequence[TrajectoryRecord],
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    trainable_parameters: Sequence[nn.Parameter],
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    policy_trajectories = [trajectory for trajectory in trajectories if trajectory.policy_steps]
    steps = flatten_policy_steps(policy_trajectories)
    has_advantage = any(
        abs(float(trajectory.advantage)) > args.advantage_eps
        for trajectory in policy_trajectories
    )
    trajectory_advantage_mean = (
        float(np.mean([trajectory.advantage for trajectory in policy_trajectories]))
        if policy_trajectories
        else 0.0
    )
    step_advantage_mean = (
        float(np.mean([advantage for _, advantage in steps])) if steps else 0.0
    )
    empty = {
        "update/performed": 0.0,
        "update/steps": float(len(steps)),
        "update/trajectories": float(len(policy_trajectories)),
        "update/optimizer_steps": 0.0,
        "update/trajectory_weighted_advantage_mean": trajectory_advantage_mean,
        "update/step_weighted_advantage_mean": step_advantage_mean,
        "update/total_loss": 0.0,
        "update/policy_loss": 0.0,
        "update/reverse_kl_to_ref": 0.0,
        "update/forward_kl_to_ref": 0.0,
        "update/entropy": 0.0,
        "update/ratio_mean": 0.0,
        "update/clip_fraction": 0.0,
    }
    if not steps or not has_advantage:
        return empty

    # Rollouts and stored old log-probabilities are produced with dropout off.
    # Eval mode does not disable autograd, so policy gradients still flow.
    model.eval()
    ref_model.eval()
    totals: Dict[str, float] = defaultdict(float)
    metric_trajectories = 0
    optimizer_steps = 0
    for _ in range(max(1, int(args.update_epochs))):
        shuffled = list(policy_trajectories)
        random.shuffle(shuffled)
        packs = pack_policy_trajectories(shuffled, args.update_batch_size)
        optimizer.zero_grad(set_to_none=True)
        for pack in packs:
            chunk: List[Tuple[Dict[str, Any], float, int]] = []
            for local_trajectory_index, trajectory in enumerate(pack):
                chunk.extend(
                    (step, trajectory.advantage, local_trajectory_index)
                    for step in trajectory.policy_steps
                )
            feature_keys = tuple(chunk[0][0]["features"].keys())
            batch = {
                key: torch.stack([item[0]["features"][key] for item in chunk]).to(device)
                for key in feature_keys
            }
            actions = torch.tensor([item[0]["action_idx"] for item in chunk], device=device)
            old_logprobs = torch.tensor([item[0]["old_logprob"] for item in chunk], device=device)
            advantages = torch.tensor([item[1] for item in chunk], device=device)
            temperatures = torch.tensor(
                [item[0].get("temperature", 1.0) for item in chunk], device=device
            )
            trajectory_indices = torch.tensor([item[2] for item in chunk], device=device)

            with amp_context(device, args.amp):
                logits = model(batch)
                with torch.no_grad():
                    ref_logits = ref_model(batch)
                loss, metrics = grpo_loss(
                    logits,
                    ref_logits,
                    actions,
                    old_logprobs,
                    advantages,
                    temperatures,
                    args.clip_eps,
                    args.kl_coef,
                    args.entropy_coef,
                    trajectory_indices=trajectory_indices,
                )
                pack_trajectory_count = len(pack)
                scaled_loss = loss * (
                    pack_trajectory_count / max(len(policy_trajectories), 1)
                )
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            metric_trajectories += pack_trajectory_count
            for key, value in metrics.items():
                totals[key] += float(value) * pack_trajectory_count
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_parameters, args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(trainable_parameters, args.max_grad_norm)
            optimizer.step()
        optimizer_steps += 1
    result = {
        f"update/{key}": value / max(metric_trajectories, 1)
        for key, value in totals.items()
    }
    result["update/performed"] = 1.0
    result["update/steps"] = float(len(steps))
    result["update/trajectories"] = float(len(policy_trajectories))
    result["update/optimizer_steps"] = float(optimizer_steps)
    result["update/trajectory_weighted_advantage_mean"] = trajectory_advantage_mean
    result["update/step_weighted_advantage_mean"] = step_advantage_mean
    return result

def _worker_rollout_seed(planner: SamplingMemPrismVLMPlanner, seed: int) -> None:
    planner.rollout_seed = int(seed)
    planner._sampling_generator.manual_seed(int(seed))


def _run_one_trajectory(
    env: OfficialAlfredTrainEnv,
    planner: SamplingMemPrismVLMPlanner,
    task: Mapping[str, Any],
    job: Mapping[str, Any],
    args: argparse.Namespace,
) -> TrajectoryRecord:
    record = TrajectoryRecord(
        trajectory_id=str(job["trajectory_id"]),
        group_id=int(job["group_id"]),
        group_slot=int(job["group_slot"]),
        split_index=int(task["split_index"]),
        task=str(task["task"]),
        repeat_idx=int(task["repeat_idx"]),
        instruction=str(task["instruction"]),
        seed=int(job["seed"]),
    )
    try:
        env.set_task_entry(task)
        env.log_path = str(
            args.output_dir
            / "rollout_env"
            / f"iter_{int(job['iteration']):04d}"
            / f"trajectory_{record.group_slot:02d}"
        )
        obs = env.reset()
        image_path = env.save_image(obs)
        instruction = env.episode_language_instruction
        observation_text = build_text_observation(
            env,
            instruction,
            env._current_step,
            observation=obs,
        )
        _worker_rollout_seed(planner, record.seed)
        planner.reset()
        planner.set_actions(env.language_skill_set)

        done = False
        info: Dict[str, Any] = {
            "task_success": 0.0,
            "task_progress": 0.0,
            "env_step": 0,
        }
        consecutive_parse_errors = 0
        step_limit = min(args.max_steps, env._max_episode_steps)
        while (
            not done
            and env._current_step < step_limit
            and record.planner_attempts < args.max_planner_attempts
        ):
            planner_obs = {
                "image_path": image_path,
                "observation_text": observation_text,
            }
            action, reasoning = planner.act(planner_obs, instruction)
            record.planner_attempts += 1
            if action == -2:
                break
            if action == -1:
                consecutive_parse_errors += 1
                record.parse_errors += 1
                if consecutive_parse_errors >= 30:
                    break
                continue
            consecutive_parse_errors = 0
            action_list = action if isinstance(action, list) else [action]
            for env_action in action_list:
                if env._current_step >= min(args.max_steps, env._max_episode_steps):
                    done = True
                    break
                before_text = observation_text
                obs, step_reward, done, info = env.step(env_action, reasoning=reasoning)
                image_path = env.save_image(obs)
                observation_text = build_text_observation(
                    env,
                    instruction,
                    env._current_step,
                    observation=obs,
                )
                planner.update_info(
                    info,
                    result_observation_text=observation_text,
                    before_observation_text=before_text,
                    reward=step_reward,
                    task_goal=instruction,
                    post_action_image_path=image_path,
                )
                record.invalid_actions += int(not bool(info.get("last_action_success", 0.0)))
                if done or not bool(info.get("last_action_success", 0.0)):
                    break

        record.task_success = float(info.get("task_success", 0.0))
        record.task_progress = float(info.get("task_progress", 0.0))
        record.reward = trajectory_reward(
            record.task_success,
            record.task_progress,
            args.progress_reward_coef,
        )
        record.env_steps = int(info.get("env_step", env._current_step))
        record.policy_steps = planner.serializable_policy_steps()
        record.finished = bool(done or env._current_step >= step_limit)
        env.save_episode_log()
    except Exception as exc:
        record.error = f"{type(exc).__name__}: {exc}"
        record.policy_steps = planner.serializable_policy_steps()
        record.env_steps = int(getattr(env, "_current_step", 0) or 0)
    return record


def run_worker(args: argparse.Namespace) -> int:
    _configure_worker_torch_threads(args.worker_torch_threads)
    print(
        f"[worker {args.worker_id}] thread limits: "
        f"torch={torch.get_num_threads()} "
        f"interop={torch.get_num_interop_threads()} "
        f"omp={os.environ.get('OMP_NUM_THREADS')} "
        f"mkl={os.environ.get('MKL_NUM_THREADS')} "
        f"openblas={os.environ.get('OPENBLAS_NUM_THREADS')}",
        flush=True,
    )
    if args.worker_jobs_file is None or args.worker_output is None:
        raise ValueError("worker mode requires --worker-jobs-file and --worker-output")
    if args.rollout_checkpoint is None:
        raise ValueError("worker mode requires --rollout-checkpoint")
    jobs = json.loads(args.worker_jobs_file.read_text(encoding="utf-8"))
    rollout_fingerprint = args.rollout_fingerprint or _sha256_file(
        args.rollout_checkpoint
    )
    records, complete = _load_worker_records(
        args.worker_output,
        jobs,
        args.worker_id,
        rollout_fingerprint,
    )
    revision = time.time_ns()
    _write_worker_progress(
        args.worker_output,
        revision=revision,
        worker_id=args.worker_id,
        status="starting",
        completed=len(records),
        total=len(jobs),
    )
    if not jobs:
        _persist_worker_records(
            args.worker_output,
            jobs,
            args.worker_id,
            rollout_fingerprint,
            [],
            complete=True,
        )
        revision += 1
        _write_worker_progress(
            args.worker_output,
            revision=revision,
            worker_id=args.worker_id,
            status="complete",
            completed=0,
            total=0,
        )
        return 0
    if complete:
        print(
            f"[worker {args.worker_id}] reusing {len(records)}/{len(jobs)} trajectories",
            flush=True,
        )
        revision += 1
        _write_worker_progress(
            args.worker_output,
            revision=revision,
            worker_id=args.worker_id,
            status="complete",
            completed=len(records),
            total=len(jobs),
            last_trajectory_id=records[-1].trajectory_id if records else "",
        )
        return 0
    dataset = OfficialAlfredTaskDataset(
        args.alfred_data_root,
        args.split_file,
        args.train_split,
    )
    first_task = dataset.get(int(jobs[0]["split_index"])).to_env_entry()
    worker_root = args.output_dir / "worker_views" / f"worker_{args.worker_id}"
    env = OfficialAlfredTrainEnv(
        data_root=args.alfred_data_root,
        task_entry=first_task,
        exp_name=f"alfred_grpo/worker_{args.worker_id}",
        resolution=args.resolution,
    )
    planner: Optional[SamplingMemPrismVLMPlanner] = None
    records_by_id = {record.trajectory_id: record for record in records}
    records = list(records_by_id.values())
    try:
        obs = env.reset()
        del obs
        examples = EB_AlfredEvaluator._load_examples("base")
        planner = SamplingMemPrismVLMPlanner(
            args.model_name,
            "remote",
            env.language_skill_set,
            alfred_system_prompt,
            examples,
            n_shot=args.n_shots,
            obs_key="head_rgb",
            chat_history=False,
            language_only=False,
            use_feedback=True,
            multistep=0,
            tp=1,
            planner_checkpoint=str(args.rollout_checkpoint),
            planner_device=args.planner_device,
            planner_text_model_name=args.planner_text_model_name,
            planner_history_steps=args.planner_history_steps,
            planner_window_summary_channel=args.planner_window_summary_channel,
            view_save_dir=str(worker_root),
            view_save_every=max(1, args.save_view_every),
            use_phi_model=bool(args.use_phi_model),
            phi_model_name=args.phi_model_name,
            phi_api_base=args.phi_api_base,
            rollout_seed=int(jobs[0]["seed"]),
            view_temperature=args.rollout_temperature,
        )
        for job in jobs:
            trajectory_id = str(job["trajectory_id"])
            if trajectory_id in records_by_id:
                continue
            revision += 1
            _write_worker_progress(
                args.worker_output,
                revision=revision,
                worker_id=args.worker_id,
                status="running",
                completed=len(records_by_id),
                total=len(jobs),
                active_trajectory_id=trajectory_id,
            )
            task = dataset.get(int(job["split_index"])).to_env_entry()
            record = _run_one_trajectory(env, planner, task, job, args)
            records_by_id[trajectory_id] = record
            records = [
                records_by_id[str(ordered_job["trajectory_id"])]
                for ordered_job in jobs
                if str(ordered_job["trajectory_id"]) in records_by_id
            ]
            _persist_worker_records(
                args.worker_output,
                jobs,
                args.worker_id,
                rollout_fingerprint,
                records,
                complete=False,
            )
            revision += 1
            _write_worker_progress(
                args.worker_output,
                revision=revision,
                worker_id=args.worker_id,
                status="running",
                completed=len(records),
                total=len(jobs),
                last_trajectory_id=trajectory_id,
            )
            print(
                f"[worker {args.worker_id}] completed {len(records)}/{len(jobs)} "
                f"{trajectory_id}",
                flush=True,
            )
    finally:
        env.close()

    records = [
        records_by_id[str(job["trajectory_id"])]
        for job in jobs
    ]
    _persist_worker_records(
        args.worker_output,
        jobs,
        args.worker_id,
        rollout_fingerprint,
        records,
        complete=True,
    )
    revision += 1
    _write_worker_progress(
        args.worker_output,
        revision=revision,
        worker_id=args.worker_id,
        status="complete",
        completed=len(records),
        total=len(jobs),
        last_trajectory_id=records[-1].trajectory_id if records else "",
    )
    return 0


def _worker_command(
    args: argparse.Namespace,
    worker_id: int,
    jobs_file: Path,
    output_file: Path,
    rollout_checkpoint: Path,
    rollout_fingerprint: str,
) -> List[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-mode",
        "--worker-id", str(worker_id),
        "--worker-torch-threads", str(args.worker_torch_threads),
        "--worker-jobs-file", str(jobs_file),
        "--worker-output", str(output_file),
        "--rollout-checkpoint", str(rollout_checkpoint),
        "--rollout-fingerprint", rollout_fingerprint,
        "--alfred-root", str(args.alfred_root),
        "--alfred-data-root", str(args.alfred_data_root),
        "--split-file", str(args.split_file),
        "--train-split", args.train_split,
        "--output-dir", str(args.output_dir),
        "--model-name", args.model_name,
        "--n-shots", str(args.n_shots),
        "--resolution", str(args.resolution),
        "--planner-device", args.planner_device,
        "--planner-text-model-name", args.planner_text_model_name,
        "--planner-history-steps", str(args.planner_history_steps),
        "--planner-window-summary-channel", args.planner_window_summary_channel,
        "--save-view-every", str(args.save_view_every),
        "--use-phi-model", str(args.use_phi_model),
        "--phi-model-name", args.phi_model_name,
        "--phi-api-base", args.phi_api_base,
        "--rollout-temperature", str(args.rollout_temperature),
        "--max-steps", str(args.max_steps),
        "--max-planner-attempts", str(args.max_planner_attempts),
        "--progress-reward-coef", str(args.progress_reward_coef),
    ]
    return command


def collect_parallel_rollouts(
    args: argparse.Namespace,
    jobs: Sequence[Mapping[str, Any]],
    rollout_checkpoint: Path,
    iteration: int,
    progress_callback: Optional[Callable[[int, int, int], None]] = None,
) -> List[TrajectoryRecord]:
    if not jobs:
        return []
    worker_count = min(max(1, args.num_workers), len(jobs))
    displays = [item.strip().lstrip(":") for item in args.worker_displays.split(",") if item.strip()]
    if len(displays) < worker_count or len(set(displays[:worker_count])) != worker_count:
        raise ValueError(
            f"Need {worker_count} unique worker displays; got {displays}"
        )
    chunks: List[List[Mapping[str, Any]]] = [[] for _ in range(worker_count)]
    # Assign each GROUP (all group_size rollouts of one task) to a single worker
    # so that a stalled/failed worker only makes its own group incomplete,
    # instead of leaving every group short (which round-robin per-job would).
    group_ids_ordered = sorted({job["group_id"] for job in jobs})
    group_to_worker = {
        gid: ordinal % worker_count
        for ordinal, gid in enumerate(group_ids_ordered)
    }
    for job in jobs:
        chunks[group_to_worker[job["group_id"]]].append(job)
    iteration_root = args.output_dir / "worker_runs" / f"iter_{iteration:04d}"
    iteration_root.mkdir(parents=True, exist_ok=True)
    rollout_fingerprint = _sha256_file(rollout_checkpoint)
    workers: List[Dict[str, Any]] = []
    completed_outputs: List[Tuple[int, Path, List[Mapping[str, Any]]]] = []
    for worker_id, chunk in enumerate(chunks):
        jobs_file = iteration_root / f"worker_{worker_id}_jobs.json"
        output_file = iteration_root / f"worker_{worker_id}_rollouts.pt"
        log_file = iteration_root / f"worker_{worker_id}.log"
        write_json(jobs_file, chunk)
        _, already_complete = _load_worker_records(
            output_file,
            chunk,
            worker_id,
            rollout_fingerprint,
        )
        if already_complete:
            completed_outputs.append((worker_id, output_file, chunk))
            continue
        env = os.environ.copy()
        _set_worker_thread_env(env, args.worker_torch_threads)
        env["DISPLAY"] = f":{displays[worker_id]}"
        env["EB_ALFRED_X_DISPLAY"] = displays[worker_id]
        env["PYTHONPATH"] = os.pathsep.join([
            str(MEMCOMPILER_ROOT),
            str(EMBODIEDBENCH_ROOT),
            env.get("PYTHONPATH", ""),
        ])
        log_handle = log_file.open("a", encoding="utf-8")
        process = subprocess.Popen(
            _worker_command(
                args,
                worker_id,
                jobs_file,
                output_file,
                rollout_checkpoint,
                rollout_fingerprint,
            ),
            cwd=str(EMBODIEDBENCH_ROOT),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        now = time.monotonic()
        revision, completed, total, active_trajectory_id = _read_worker_progress(
            _worker_progress_path(output_file)
        )
        workers.append({
            "worker_id": worker_id,
            "chunk": chunk,
            "process": process,
            "log_handle": log_handle,
            "log_file": log_file,
            "output_file": output_file,
            "started_at": now,
            "last_progress_at": now,
            "revision": revision,
            "completed": completed,
            "total": total or len(chunk),
            "active_trajectory_id": active_trajectory_id,
        })

    def terminate_worker(process: subprocess.Popen[Any]) -> None:
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

    def log_tail(log_file: Path) -> str:
        if not log_file.is_file():
            return ""
        return "\n".join(
            log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        )

    failures: List[str] = []
    last_progress_report = 0.0
    precompleted = sum(len(chunk) for _, _, chunk in completed_outputs)
    try:
        active = list(workers)
        while active:
            now = time.monotonic()
            for worker in list(active):
                revision, completed, total, active_trajectory_id = _read_worker_progress(
                    _worker_progress_path(worker["output_file"])
                )
                if revision != worker["revision"]:
                    worker["revision"] = revision
                    worker["completed"] = completed
                    worker["total"] = total or len(worker["chunk"])
                    worker["active_trajectory_id"] = active_trajectory_id
                    worker["last_progress_at"] = now

                return_code = worker["process"].poll()
                if return_code is not None:
                    if not worker["log_handle"].closed:
                        worker["log_handle"].close()
                    _, complete = _load_worker_records(
                        worker["output_file"],
                        worker["chunk"],
                        worker["worker_id"],
                        rollout_fingerprint,
                    )
                    if return_code == 0 and complete:
                        completed_outputs.append((
                            worker["worker_id"],
                            worker["output_file"],
                            worker["chunk"],
                        ))
                    else:
                        failures.append(
                            f"worker {worker['worker_id']} rc={return_code}, "
                            f"persisted={worker['completed']}/{worker['total']}\n"
                            f"{log_tail(worker['log_file'])}"
                        )
                    active.remove(worker)
                    continue

                timeout_reason = _worker_timeout_reason(
                    now=now,
                    started_at=worker["started_at"],
                    last_progress_at=worker["last_progress_at"],
                    hard_timeout_seconds=args.worker_timeout_seconds,
                    stall_timeout_seconds=args.worker_stall_timeout_seconds,
                    completed=worker["completed"],
                    total=worker["total"],
                )
                if timeout_reason:
                    terminate_worker(worker["process"])
                    if not worker["log_handle"].closed:
                        worker["log_handle"].close()
                    failures.append(
                        f"worker {worker['worker_id']} {timeout_reason}; "
                        f"active={worker['active_trajectory_id'] or 'unknown'}\n"
                        f"{log_tail(worker['log_file'])}"
                    )
                    active.remove(worker)
            if progress_callback is not None and now - last_progress_report >= 60.0:
                persisted = precompleted + sum(
                    int(worker["completed"]) for worker in workers
                )
                progress_callback(persisted, len(jobs), len(active))
                last_progress_report = now
            if active:
                time.sleep(1.0)
    finally:
        for worker in workers:
            terminate_worker(worker["process"])
            if not worker["log_handle"].closed:
                worker["log_handle"].close()
    # Collect trajectories from workers that finished. A stalled/failed worker
    # only owns whole groups (see chunk assignment above), so we simply drop any
    # group that did not produce all group_size rollouts and keep the rest.
    trajectories: List[TrajectoryRecord] = []
    for worker_id, output_file, chunk in completed_outputs:
        records, complete = _load_worker_records(
            output_file,
            chunk,
            worker_id,
            rollout_fingerprint,
        )
        if not complete:
            failures.append(
                f"worker {worker_id} output became incomplete: {output_file}"
            )
            continue
        trajectories.extend(records)

    by_group: Dict[int, List[TrajectoryRecord]] = {}
    for record in trajectories:
        by_group.setdefault(record.group_id, []).append(record)
    # GRPO advantages are computed within a group, so only fully-populated
    # groups may be used; partial groups are discarded.
    complete_groups = {
        gid: recs for gid, recs in by_group.items()
        if len(recs) == args.group_size
    }
    total_groups = len({job["group_id"] for job in jobs})
    dropped = total_groups - len(complete_groups)
    if dropped or failures:
        print(
            f"[rollout] kept {len(complete_groups)}/{total_groups} complete "
            f"group(s); dropped {dropped} incomplete. Worker issues:\n"
            + "\n\n".join(failures),
            flush=True,
        )
    if not complete_groups:
        raise RuntimeError(
            "ALFRED rollout produced no complete group:\n" + "\n\n".join(failures)
        )

    trajectories = [rec for recs in complete_groups.values() for rec in recs]
    trajectories.sort(key=lambda item: (item.group_id, item.group_slot))
    if progress_callback is not None:
        progress_callback(len(jobs), len(jobs), 0)
    return trajectories


def build_rollout_jobs(
    dataset: OfficialAlfredTaskDataset,
    args: argparse.Namespace,
    iteration: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(args.seed + iteration * 1000003)
    jobs: List[Dict[str, Any]] = []
    for task_offset in range(args.tasks_per_iteration):
        split_index = rng.randrange(len(dataset))
        group_id = (iteration - 1) * args.tasks_per_iteration + task_offset
        for group_slot in range(args.group_size):
            rollout_seed = (
                args.seed * 1000000007
                + group_id * 1009
                + group_slot
            ) % (2**31 - 1)
            jobs.append({
                "iteration": iteration,
                "group_id": group_id,
                "group_slot": group_slot,
                "split_index": split_index,
                "seed": rollout_seed,
                "trajectory_id": f"iter{iteration:04d}_g{group_id:06d}_s{group_slot:02d}",
            })
    return jobs


def save_grpo_checkpoint(
    path: Path,
    model: ViewPolicyModel,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    scaler: Any,
    args: argparse.Namespace,
    iteration: int,
    metrics: Mapping[str, float],
) -> None:
    save_checkpoint(path, model, optimizer, args, "grpo_alfred", iteration, metrics)
    checkpoint = load_torch(path)
    checkpoint["scheduler_state_dict"] = scheduler.state_dict() if scheduler is not None else None
    checkpoint["scaler_state_dict"] = scaler.state_dict() if hasattr(scaler, "state_dict") else None
    checkpoint["resume_next_iteration"] = int(iteration) + 1
    checkpoint["rng_state"] = _capture_rng_state()
    checkpoint["reference_checkpoint"] = str(args.ref_checkpoint)
    checkpoint["reference_checkpoint_sha256"] = args.reference_checkpoint_sha256
    _atomic_torch_save(path, checkpoint)


def run_benchmark_validation(
    args: argparse.Namespace,
    checkpoint: Path,
    iteration: int,
) -> Dict[str, float]:
    exp_name = f"{args.output_dir.name}_val_iter_{iteration:04d}"
    command = [
        sys.executable,
        "-m",
        "agent_system.environments.env_package.eb_alfred.parallel_eval",
        "--model_name", args.model_name,
        "--model_type", "remote",
        "--exp_name", exp_name,
        "--eval_sets", args.val_sets,
        "--num_workers", str(args.val_workers),
        "--down_sample_ratio", "1.0",
        "--n_shots", str(args.n_shots),
        "--resolution", str(args.resolution),
        "--env_feedback", "1",
        "--planner_checkpoint", str(checkpoint),
        "--planner_device", args.planner_device,
        "--planner_text_model_name", args.planner_text_model_name,
        "--planner_history_steps", str(args.planner_history_steps),
        "--save_view_every", "1",
        "--use_phi_model", str(args.use_phi_model),
        "--phi_model_name", args.phi_model_name,
        "--phi_api_base", args.phi_api_base,
    ]
    validation_root = args.output_dir / "validation" / f"iter_{iteration:04d}"
    validation_root.mkdir(parents=True, exist_ok=True)
    log_path = validation_root / "validation.log"
    env = os.environ.copy()
    env["EB_ALFRED_X_DISPLAYS"] = args.worker_displays
    env["PYTHONPATH"] = os.pathsep.join([
        str(MEMCOMPILER_ROOT),
        str(EMBODIEDBENCH_ROOT),
        env.get("PYTHONPATH", ""),
    ])
    with log_path.open("w", encoding="utf-8") as log_handle:
        completed = subprocess.run(
            command,
            cwd=str(EMBODIEDBENCH_ROOT),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if completed.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:])
        raise RuntimeError(f"Benchmark validation failed rc={completed.returncode}:\n{tail}")
    summary_path = (
        EMBODIEDBENCH_ROOT
        / "running"
        / "eb_alfred"
        / f"{args.model_name.split('/')[-1]}_{exp_name}"
        / "results"
        / "summary.json"
    )
    if not summary_path.is_file():
        raise FileNotFoundError(f"Validation summary not found: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    write_json(validation_root / "summary.json", summary)
    episode_count = len(list(summary_path.parent.glob("episode_*_final_res.json")))
    return {
        "val/task_success": float(summary.get("task_success", 0.0)),
        "val/task_progress": float(summary.get("task_progress", 0.0)),
        "val/reward": float(summary.get("reward", 0.0)),
        "val/invalid_action_ratio": float(summary.get("num_invalid_action_ratio", 0.0)),
        "val/episodes": float(episode_count),
    }


def rollout_metrics(trajectories: Sequence[TrajectoryRecord]) -> Dict[str, float]:
    actions = [
        int(step["action_idx"])
        for trajectory in trajectories
        for step in trajectory.policy_steps
    ]
    entropies = [
        float(step["rollout_entropy"])
        for trajectory in trajectories
        for step in trajectory.policy_steps
    ]
    metrics = {
        "train/trajectories": float(len(trajectories)),
        "train/success": float(np.mean([item.task_success for item in trajectories])) if trajectories else 0.0,
        "train/progress": float(np.mean([item.task_progress for item in trajectories])) if trajectories else 0.0,
        "train/reward": float(np.mean([item.reward for item in trajectories])) if trajectories else 0.0,
        "train/env_steps": float(np.mean([item.env_steps for item in trajectories])) if trajectories else 0.0,
        "train/planner_attempts": float(np.mean([item.planner_attempts for item in trajectories])) if trajectories else 0.0,
        "train/invalid_actions": float(np.mean([item.invalid_actions for item in trajectories])) if trajectories else 0.0,
        "train/parse_errors": float(np.mean([item.parse_errors for item in trajectories])) if trajectories else 0.0,
        "train/worker_error_rate": float(np.mean([bool(item.error) for item in trajectories])) if trajectories else 0.0,
        "train/rollout_entropy": float(np.mean(entropies)) if entropies else 0.0,
    }
    metrics.update(empirical_distribution_metrics(actions, "train/actions"))
    return metrics


def restore_training_state(
    args: argparse.Namespace,
    model: ViewPolicyModel,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    scaler: Any,
) -> int:
    if args.resume_checkpoint is None:
        return int(args.start_iteration or 1)
    checkpoint = load_torch(args.resume_checkpoint)
    load_checkpoint(args.resume_checkpoint, model)
    if not args.no_resume_optimizer and checkpoint.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if checkpoint.get("scaler_state_dict") and hasattr(scaler, "load_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
    if checkpoint.get("rng_state"):
        _restore_rng_state(checkpoint["rng_state"])
    if args.start_iteration is not None:
        return int(args.start_iteration)
    return int(checkpoint.get("resume_next_iteration", int(checkpoint.get("epoch", 0)) + 1))


def main() -> int:
    args = parse_args()
    if args.worker_mode:
        return run_worker(args)

    def interrupt_main(_signum, _frame):
        raise KeyboardInterrupt

    for shutdown_signal in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(shutdown_signal, interrupt_main)

    dataset = OfficialAlfredTaskDataset(
        args.alfred_data_root,
        args.split_file,
        args.train_split,
    )
    data_summary = dataset.validate(max_records=args.validate_records)
    print(json.dumps(data_summary, ensure_ascii=False, indent=2))
    if args.validate_data_only:
        return 0
    if len(dataset) != 21023 and args.train_split == "train":
        raise ValueError(f"Expected 21023 official ALFRED train annotations, got {len(dataset)}")
    if args.group_size != 16:
        raise ValueError("The approved ALFRED GRPO configuration requires --group-size 16")
    if not args.init_checkpoint.is_file():
        raise FileNotFoundError(f"Initial checkpoint not found: {args.init_checkpoint}")
    if not args.ref_checkpoint.is_file():
        raise FileNotFoundError(f"Reference checkpoint not found: {args.ref_checkpoint}")
    args.reference_checkpoint_sha256 = _sha256_file(args.ref_checkpoint)
    if args.resume_checkpoint is not None:
        resume_payload = load_torch(args.resume_checkpoint)
        recorded_ref_hash = str(
            resume_payload.get("reference_checkpoint_sha256", "")
        )
        if recorded_ref_hash and recorded_ref_hash != args.reference_checkpoint_sha256:
            raise ValueError(
                "Reference checkpoint differs from the checkpoint used by the "
                "run being resumed"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_config_path = args.output_dir / "run_config.json"
    if run_config_path.exists():
        write_json(
            args.output_dir / f"resume_config_{int(time.time())}.json",
            vars(args),
        )
    else:
        write_json(run_config_path, vars(args))
    write_json(args.output_dir / "data_summary.json", data_summary)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model_checkpoint = args.resume_checkpoint or args.init_checkpoint
    model = build_model(model_checkpoint, device)
    ref_model = build_model(args.ref_checkpoint, device)
    ref_model.eval()
    for parameter in ref_model.parameters():
        parameter.requires_grad = False
    trainable_parameters = set_trainable_parameters(model, args.train_mode)
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler: Optional[Any] = None
    if args.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, args.iterations),
            eta_min=args.lr * args.min_lr_ratio,
        )
    scaler = make_grad_scaler(
        enabled=(args.amp == "fp16" and device.type == "cuda")
    )
    start_iteration = restore_training_state(args, model, optimizer, scheduler, scaler)
    logger = WandbLogger(args)
    metrics_path = args.output_dir / "metrics.jsonl"
    best_score: Optional[float] = None
    best_path = args.output_dir / "best.pt"
    if best_path.is_file():
        previous = load_torch(best_path).get("metrics", {})
        best_score = float(previous.get("val/task_success", -1.0)) + (
            args.progress_reward_coef
            * float(previous.get("val/task_progress", -1.0))
        )

    exit_code = 1
    last_metrics: Dict[str, float] = {}
    try:
        for iteration in range(start_iteration, args.iterations + 1):
            started = time.time()
            rollout_checkpoint = args.output_dir / "rollout_policy.pt"
            save_grpo_checkpoint(
                rollout_checkpoint,
                model,
                None,
                None,
                scaler,
                args,
                iteration - 1,
                {},
            )
            jobs = build_rollout_jobs(dataset, args, iteration)
            trajectories = collect_parallel_rollouts(
                args,
                jobs,
                rollout_checkpoint,
                iteration,
                progress_callback=lambda completed, total, active_workers: (
                    logger.log_rollout_progress(
                        iteration, completed, total, active_workers
                    )
                ),
            )
            advantage_metrics = apply_group_advantages(
                trajectories,
                args.advantage_eps,
                expected_group_size=args.group_size,
            )
            update_metrics = update_model_from_rollouts(
                model,
                ref_model,
                trajectories,
                optimizer,
                scaler,
                trainable_parameters,
                device,
                args,
            )
            if scheduler is not None and update_metrics["update/performed"] > 0:
                scheduler.step()
            metrics: Dict[str, float] = {
                "iteration": float(iteration),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "elapsed_sec": float(time.time() - started),
                "speed/trajectories_per_hour": float(
                    len(trajectories) * 3600.0 / max(time.time() - started, 1e-6)
                ),
                **rollout_metrics(trajectories),
                **advantage_metrics,
                **update_metrics,
            }
            if device.type == "cuda":
                metrics["gpu/memory_allocated_gb"] = float(torch.cuda.memory_allocated(device) / 2**30)
                metrics["gpu/max_memory_allocated_gb"] = float(torch.cuda.max_memory_allocated(device) / 2**30)

            iteration_checkpoint = args.output_dir / f"grpo_iter_{iteration}.pt"
            save_grpo_checkpoint(
                iteration_checkpoint,
                model,
                optimizer,
                scheduler,
                scaler,
                args,
                iteration,
                metrics,
            )
            if args.save_rollouts:
                torch.save(
                    {"trajectories": [item.__dict__ for item in trajectories]},
                    args.output_dir / f"rollouts_iter_{iteration}.pt",
                )
                write_jsonl(
                    args.output_dir / f"rollouts_iter_{iteration}.jsonl",
                    [item.public_dict() for item in trajectories],
                )

            should_validate = (
                not args.skip_validation
                and args.val_every > 0
                and iteration % args.val_every == 0
            )
            if should_validate:
                val_metrics = run_benchmark_validation(
                    args,
                    iteration_checkpoint,
                    iteration,
                )
                metrics.update(val_metrics)
                score = val_metrics["val/task_success"] + (
                    args.progress_reward_coef
                    * val_metrics["val/task_progress"]
                )
                if best_score is None or score >= best_score:
                    best_score = score
                    save_grpo_checkpoint(
                        best_path,
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        args,
                        iteration,
                        metrics,
                    )

            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(jsonable(metrics), ensure_ascii=False) + "\n")
            logger.log(metrics, step=iteration)
            last_metrics = metrics
            if iteration % max(1, args.print_every) == 0:
                print(json.dumps(jsonable(metrics), ensure_ascii=False), flush=True)

        save_grpo_checkpoint(
            args.output_dir / "final.pt",
            model,
            optimizer,
            scheduler,
            scaler,
            args,
            args.iterations,
            last_metrics,
        )
        exit_code = 0
        return 0
    finally:
        logger.finish(exit_code=exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
