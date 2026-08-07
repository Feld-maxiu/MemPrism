#!/usr/bin/env python3
"""Sparse GRPO training for the MemPrism ALFWorld view planner.

This script keeps the task VLM, view compiler, and event extractor frozen. It
updates the lightweight view planner initialized from a Step D1 checkpoint.
The default train mode updates the planner body and 144-way view action head
while keeping the encoder and entity hint head frozen.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_ALFWORLD_ROOT = REPO_ROOT / "agent_system" / "environments" / "env_package" / "alfworld"
for path in (REPO_ROOT, LOCAL_ALFWORLD_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from agent_system.event_stream.event_stream import EventStream  # noqa: E402
from agent_system.view_compiler.compiler import OpticCompiler  # noqa: E402
from agent_system.view_compiler.view_types import ALL_VIEW_ACTIONS, get_action_by_index, view_action_to_dict  # noqa: E402
from agent_system.view_planner.encoder import EventWindowSummarizer, MiniLMTextEncoder  # noqa: E402
from agent_system.view_planner.training.joint_trainer import (  # noqa: E402
    action_index_to_axes,
    action_index_to_factors,
)
from scripts.evaluate_gpt_reference_policy_alfworld import (  # noqa: E402
    _check_alfworld_data,
    as_llm_action,
    build_env_manager,
    choose_fallback_action,
    snap_to_admissible,
    task_type_from_gamefile,
    write_json,
    write_jsonl,
)
from scripts.evaluate_memcompiler_planner_alfworld import (  # noqa: E402
    build_view_prompt,
    policy_admissible_actions,
    response_usage_int,
    render_planner_view,
    save_view_image,
)
from scripts.evaluate_optical_view_vs_text_alfworld import (  # noqa: E402
    VLMModelClient,
    _append_step_to_stream,
    _build_phi_annotator,
    encode_image_base64,
    parse_prediction,
    validate_model_id,
)
from scripts.generate_memcompiler_distill_data import extract_global_stats  # noqa: E402
from scripts.train_memcompiler_view_planner import (  # noqa: E402
    ViewPolicyModel,
    amp_context,
    load_checkpoint,
    load_torch,
    make_grad_scaler,
    save_checkpoint,
)


DEFAULT_D1_CHECKPOINT = Path("checkpoints/planner_alfworld_minilm_v3_cls_w8_d1_soft1_cosine50/d1_epoch_50.pt")


@dataclass
class PlannerStepRecord:
    features: Dict[str, torch.Tensor]
    action_idx: int
    old_logprob: float
    ref_log_probs: torch.Tensor
    rollout_entropy: float
    argmax_changed: bool
    group_id: int
    episode_id: str
    step_idx: int


@dataclass
class TrajectoryRecord:
    trajectory_id: str
    group_id: int
    group_slot: int
    gamefile: str
    task_type: str
    goal: str
    split: str
    steps: List[PlannerStepRecord] = field(default_factory=list)
    public_steps: List[Dict[str, Any]] = field(default_factory=list)
    won: bool = False
    reward: float = 0.0
    advantage: float = 0.0
    finished: bool = False
    num_steps: int = 0
    valid_flags: List[float] = field(default_factory=list)
    snapped_flags: List[float] = field(default_factory=list)
    parse_failed_flags: List[float] = field(default_factory=list)
    api_failed_flags: List[float] = field(default_factory=list)
    policy_api_retry_counts: List[float] = field(default_factory=list)
    invalid_action_retry_counts: List[float] = field(default_factory=list)


class WandbLogger:
    def __init__(self, args: argparse.Namespace) -> None:
        self.run = None
        if not args.wandb:
            return
        import wandb

        self.run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            mode=args.wandb_mode,
            tags=args.wandb_tags,
            config=jsonable(vars(args)),
        )

    def log(self, metrics: Mapping[str, Any], step: Optional[int] = None) -> None:
        if self.run is None:
            return
        clean = {key: value for key, value in metrics.items() if isinstance(value, (int, float, np.number))}
        if clean:
            self.run.log(clean, step=step)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the MemPrism ALFWorld view planner with sparse grouped GRPO.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--alfworld-data", default=os.environ.get("ALFWORLD_DATA", "~/.cache/alfworld"))
    parser.add_argument("--init-checkpoint", type=Path, default=DEFAULT_D1_CHECKPOINT)
    parser.add_argument("--resume-checkpoint", type=Path, default=None, help="GRPO checkpoint to continue the trainable planner from.")
    parser.add_argument("--ref-checkpoint", type=Path, default=None, help="Reference policy checkpoint for KL; defaults to --init-checkpoint.")
    parser.add_argument("--start-iteration", type=int, default=None, help="First global iteration to run when resuming; defaults to resume checkpoint epoch + 1.")
    parser.add_argument("--no-resume-optimizer", action="store_true", help="Do not restore optimizer state from --resume-checkpoint.")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/planner_alfworld_minilm_v3_cls_w8_d1_grpo_planner_kl02_lr3e6_g16_ent003"))
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--samples-per-iteration", type=int, default=8, help="Number of ALFWorld task groups per GRPO iteration.")
    parser.add_argument("--group-size", type=int, default=16, help="Number of sampled trajectories per task group.")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--success-reward", type=float, default=1.0)
    parser.add_argument("--advantage-eps", type=float, default=1e-8)
    parser.add_argument("--group-mismatch", choices=["error", "skip"], default="error")
    parser.add_argument("--dynamic-group-filter", action="store_true", help="Keep only reward-mixed groups for GRPO updates, resampling rollout batches until enough are collected.")
    parser.add_argument("--mixed-group-max-batches", type=int, default=4, help="Maximum rollout batches to try per iteration when --dynamic-group-filter is enabled.")
    parser.add_argument("--mixed-group-min-std", type=float, default=1e-8, help="Minimum within-group reward std required to keep a group.")

    parser.add_argument("--train-mode", choices=["head", "encoder_head", "planner"], default="planner")
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.003)
    parser.add_argument("--update-epochs", type=int, default=1)
    parser.add_argument("--update-batch-size", type=int, default=512)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    parser.add_argument("--lr-schedule", choices=["none", "cosine"], default="none")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--rollout-temperature", type=float, default=1.0)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--num-cpus-per-worker", type=float, default=0.1)
    parser.add_argument("--ray-num-cpus", type=int, default=None)
    parser.add_argument("--ray-local-mode", action="store_true")

    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--api-concurrency", type=int, default=32)
    parser.add_argument("--task-temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--model-ready-timeout", type=float, default=300.0)
    parser.add_argument("--model-ready-interval", type=float, default=2.0)
    parser.add_argument("--allow-unverified-models", action="store_true")
    parser.add_argument("--policy-api-retries", type=int, default=3)
    parser.add_argument("--policy-retry-sleep", type=float, default=2.0)
    parser.add_argument("--policy-invalid-action-retries", type=int, default=2)
    parser.add_argument("--mock", action="store_true", help="Use fallback admissible actions instead of calling the frozen task VLM.")

    parser.add_argument("--phi-backend", choices=["none", "qwen", "api", "vllm"], default="vllm")
    parser.add_argument("--qwen-model-path", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--phi-api-base", default="http://localhost:8001/v1")
    parser.add_argument("--phi-model-name", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--phi-max-new-tokens", type=int, default=1024)
    parser.add_argument("--phi-timeout", type=int, default=300)

    parser.add_argument("--recent-trace-steps", type=int, default=4)
    parser.add_argument(
        "--window-summary-channel",
        choices=["legacy", "action_frequency"],
        default="legacy",
        help="Window-summary encoder channel. Keep ALFWorld on legacy to stay compatible with existing checkpoints.",
    )
    parser.add_argument(
        "--task-history-format",
        choices=["verbose", "obs_action"],
        default="verbose",
        help="Format for textual recent history inside the task-policy prompt.",
    )
    parser.add_argument("--disable-recent-trace", action="store_true")
    parser.add_argument("--vlm-image-max-side", type=int, default=672)
    parser.add_argument("--save-view-dir", type=Path, default=None)
    parser.add_argument("--save-view-every", type=int, default=0)
    parser.add_argument("--save-rollouts", action="store_true")

    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--val-games", type=int, default=140)
    parser.add_argument("--val-split", default="eval_in_distribution", choices=["train", "eval_in_distribution", "eval_out_of_distribution"])
    parser.add_argument("--val-start-game-index", type=int, default=0)

    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--obs-dim", type=int, default=None)
    parser.add_argument("--goal-dim", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--d-feedforward", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)

    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "memprism-view"))
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--wandb-run-name", default=os.environ.get("WANDB_NAME"))
    parser.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", "online"))
    parser.add_argument("--wandb-tags", nargs="*", default=["alfworld", "planner-grpo"])
    parser.add_argument("--print-every", type=int, default=1)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def checkpoint_config(path: Path, args: argparse.Namespace) -> Dict[str, Any]:
    checkpoint = load_torch(path)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    cfg = dict(checkpoint.get("config", {}) or {})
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
        if cfg.get(key) is None:
            cfg[key] = value
    for key in ("d_model", "obs_dim", "goal_dim", "n_heads", "n_layers", "d_feedforward", "dropout"):
        override = getattr(args, key, None)
        if override is not None:
            cfg[key] = override
        setattr(args, key, cfg[key])
    return cfg


def build_model_from_checkpoint(path: Path, device: torch.device, args: argparse.Namespace) -> ViewPolicyModel:
    cfg = checkpoint_config(path, args)
    model = ViewPolicyModel(
        d_model=int(cfg["d_model"]),
        obs_dim=int(cfg["obs_dim"]),
        goal_dim=int(cfg["goal_dim"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        d_feedforward=int(cfg["d_feedforward"]),
        dropout=float(cfg["dropout"]),
    )
    load_checkpoint(path, model)
    model.to(device)
    return model


def checkpoint_epoch(path: Path) -> int:
    checkpoint = load_torch(path)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    return int(checkpoint.get("epoch", 0) or 0)


def resolve_policy_checkpoint_paths(args: argparse.Namespace) -> Tuple[Path, Path]:
    model_checkpoint = Path(args.resume_checkpoint) if getattr(args, "resume_checkpoint", None) else Path(args.init_checkpoint)
    ref_checkpoint = Path(args.ref_checkpoint) if getattr(args, "ref_checkpoint", None) else Path(args.init_checkpoint)
    return model_checkpoint, ref_checkpoint


def resolve_start_iteration(args: argparse.Namespace) -> int:
    explicit = getattr(args, "start_iteration", None)
    if explicit is not None:
        if int(explicit) < 1:
            raise ValueError("--start-iteration must be >= 1")
        return int(explicit)
    resume_checkpoint = getattr(args, "resume_checkpoint", None)
    if resume_checkpoint:
        return max(1, checkpoint_epoch(Path(resume_checkpoint)) + 1)
    return 1


def load_optimizer_state_from_checkpoint(optimizer: torch.optim.Optimizer, path: Path) -> bool:
    checkpoint = load_torch(path)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    state_dict = checkpoint.get("optimizer_state_dict")
    if not state_dict:
        return False
    try:
        optimizer.load_state_dict(state_dict)
    except ValueError as exc:
        raise RuntimeError(
            f"Cannot restore optimizer state from {path}. "
            "Use the same --train-mode as the saved run or pass --no-resume-optimizer."
        ) from exc
    return True


def load_scheduler_state_from_checkpoint(scheduler: Optional[Any], path: Path) -> bool:
    if scheduler is None:
        return False
    checkpoint = load_torch(path)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    state_dict = checkpoint.get("scheduler_state_dict")
    if not state_dict:
        return False
    scheduler.load_state_dict(state_dict)
    return True


def load_scaler_state_from_checkpoint(scaler: Any, path: Path) -> bool:
    if scaler is None or not hasattr(scaler, "load_state_dict"):
        return False
    checkpoint = load_torch(path)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    state_dict = checkpoint.get("scaler_state_dict")
    if not state_dict:
        return False
    scaler.load_state_dict(state_dict)
    return True


def save_grpo_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    scaler: Any,
    args: argparse.Namespace,
    iteration: int,
    metrics: Mapping[str, float],
) -> None:
    save_checkpoint(path, model, optimizer, args, "grpo", iteration, metrics)
    checkpoint = load_torch(path)
    if not isinstance(checkpoint, dict):
        return
    checkpoint["scheduler_state_dict"] = scheduler.state_dict() if scheduler is not None else None
    checkpoint["scaler_state_dict"] = scaler.state_dict() if scaler is not None and hasattr(scaler, "state_dict") else None
    checkpoint["resume_next_iteration"] = int(iteration) + 1
    torch.save(checkpoint, path)


def checkpoint_metric_score(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    checkpoint = load_torch(path)
    if not isinstance(checkpoint, Mapping):
        return None
    metrics = checkpoint.get("metrics", {}) or {}
    for key in ("val/success", "train/success", "success_rate"):
        if key in metrics:
            return float(metrics[key])
    return None


def set_trainable_parameters(model: nn.Module, train_mode: str) -> List[Tuple[str, nn.Parameter]]:
    for param in model.parameters():
        param.requires_grad = False

    module = model.module if hasattr(model, "module") else model
    if train_mode == "head":
        for param in module.planner.head_action.parameters():
            param.requires_grad = True
    elif train_mode == "encoder_head":
        for param in module.encoder.parameters():
            param.requires_grad = True
        for param in module.planner.head_action.parameters():
            param.requires_grad = True
    elif train_mode == "planner":
        for param in module.planner.parameters():
            param.requires_grad = True
        for param in module.planner.entity_hint_head.parameters():
            param.requires_grad = False
    else:
        raise ValueError(f"Unsupported train mode: {train_mode}")

    return [(name, param) for name, param in module.named_parameters() if param.requires_grad]


def compute_group_advantages(rewards: Sequence[float], eps: float = 1e-8) -> List[float]:
    if not rewards:
        return []
    values = torch.tensor([float(x) for x in rewards], dtype=torch.float32)
    if torch.allclose(values, values[:1], atol=eps, rtol=0.0):
        return [0.0 for _ in rewards]
    mean = values.mean()
    std = values.std(unbiased=False)
    if float(std.item()) <= eps:
        return [0.0 for _ in rewards]
    return ((values - mean) / (std + eps)).tolist()


def grpo_loss(
    logits: torch.Tensor,
    action_indices: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    ref_log_probs: torch.Tensor,
    clip_eps: float,
    kl_coef: float,
    entropy_coef: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    theta_log_probs = F.log_softmax(logits, dim=-1)
    theta_probs = theta_log_probs.exp()
    action_indices = action_indices.to(device=logits.device, dtype=torch.long)
    old_logprobs = old_logprobs.to(device=logits.device, dtype=logits.dtype)
    advantages = advantages.to(device=logits.device, dtype=logits.dtype)
    ref_log_probs = ref_log_probs.to(device=logits.device, dtype=logits.dtype)

    logp = theta_log_probs.gather(-1, action_indices.view(-1, 1)).squeeze(-1)
    ratio = torch.exp(logp - old_logprobs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    policy_loss = -torch.minimum(unclipped, clipped).mean()

    ref_probs = ref_log_probs.exp()
    kl_to_d1 = (ref_probs * (ref_log_probs - theta_log_probs)).sum(dim=-1).mean()
    entropy = -(theta_probs * theta_log_probs).sum(dim=-1).mean()
    total_loss = policy_loss + kl_coef * kl_to_d1 - entropy_coef * entropy

    with torch.no_grad():
        clip_fraction = ((ratio - 1.0).abs() > clip_eps).float().mean()
        approx_ratio = ratio.mean()
    return total_loss, {
        "total_loss": float(total_loss.detach().item()),
        "policy_loss": float(policy_loss.detach().item()),
        "kl_to_d1": float(kl_to_d1.detach().item()),
        "entropy": float(entropy.detach().item()),
        "clip_fraction": float(clip_fraction.detach().item()),
        "ratio_mean": float(approx_ratio.detach().item()),
    }


def action_distribution_metrics(action_indices: Sequence[int], prefix: str) -> Dict[str, float]:
    if not action_indices:
        return {}
    total = float(len(action_indices))
    metrics: Dict[str, float] = {}
    joint_counts = Counter(int(idx) for idx in action_indices)
    for idx in range(len(ALL_VIEW_ACTIONS)):
        count = joint_counts.get(idx, 0)
        if count:
            metrics[f"{prefix}/view_action/{idx}"] = float(count / total)

    idx_tensor = torch.tensor([int(idx) for idx in action_indices], dtype=torch.long)
    relation, window, outcome, granularity = action_index_to_factors(idx_tensor)
    for name, values, classes in (
        ("relation", relation, 4),
        ("window", window, 3),
        ("outcome", outcome, 4),
        ("granularity", granularity, 3),
    ):
        counts = torch.bincount(values, minlength=classes).to(dtype=torch.float32)
        probs = counts / counts.sum().clamp_min(1.0)
        for i, value in enumerate(probs.tolist()):
            if value:
                metrics[f"{prefix}/view_{name}/{i}"] = float(value)

    # Legacy combined-scope metrics remain for existing dashboards.
    tau, sigma, gamma = action_index_to_axes(idx_tensor)
    for name, values, classes in (("tau", tau, 4), ("sigma", sigma, 12), ("gamma", gamma, 3)):
        counts = torch.bincount(values, minlength=classes).to(dtype=torch.float32)
        probs = counts / counts.sum().clamp_min(1.0)
        for i, value in enumerate(probs.tolist()):
            if value:
                metrics[f"{prefix}/view_{name}/{i}"] = float(value)
    return metrics


def rollout_summary_metrics(trajectories: Sequence[TrajectoryRecord], prefix: str) -> Dict[str, float]:
    rewards = [float(t.reward) for t in trajectories]
    wins = [float(t.won) for t in trajectories]
    steps = [step for traj in trajectories for step in traj.steps]
    public_steps = [step for traj in trajectories for step in traj.public_steps]
    prompt_tokens_per_step = [
        float(step["policy_prompt_tokens"])
        for step in public_steps
        if step.get("policy_prompt_tokens") is not None
    ]
    prompt_token_calls = [
        float(step["policy_prompt_token_calls"])
        for step in public_steps
        if step.get("policy_prompt_token_calls") is not None
    ]
    metrics: Dict[str, float] = {
        f"{prefix}/episodes": float(len(trajectories)),
        f"{prefix}/success": float(np.mean(wins)) if wins else 0.0,
        f"{prefix}/reward_mean": float(np.mean(rewards)) if rewards else 0.0,
        f"{prefix}/reward_std": float(np.std(rewards)) if rewards else 0.0,
        f"{prefix}/num_steps_mean": float(np.mean([t.num_steps for t in trajectories])) if trajectories else 0.0,
        f"{prefix}/argmax_changed_rate": float(np.mean([s.argmax_changed for s in steps])) if steps else 0.0,
        f"{prefix}/rollout_entropy": float(np.mean([s.rollout_entropy for s in steps])) if steps else 0.0,
        f"{prefix}/policy_prompt_tokens_total": float(np.sum(prompt_tokens_per_step)) if prompt_tokens_per_step else 0.0,
        f"{prefix}/policy_prompt_tokens_step_count": int(len(prompt_tokens_per_step)),
        f"{prefix}/policy_prompt_tokens_per_step_mean": (
            float(np.mean(prompt_tokens_per_step)) if prompt_tokens_per_step else 0.0
        ),
        f"{prefix}/policy_prompt_tokens_per_call_mean": (
            float(np.sum(prompt_tokens_per_step) / max(np.sum(prompt_token_calls), 1.0))
            if prompt_tokens_per_step and prompt_token_calls
            else 0.0
        ),
    }
    for suffix, values in (
        ("valid_action_rate", [x for t in trajectories for x in t.valid_flags]),
        ("snapped_action_rate", [x for t in trajectories for x in t.snapped_flags]),
        ("parse_failed_rate", [x for t in trajectories for x in t.parse_failed_flags]),
        ("policy_api_failed_rate", [x for t in trajectories for x in t.api_failed_flags]),
        ("policy_api_retries_mean", [x for t in trajectories for x in t.policy_api_retry_counts]),
        ("invalid_action_retries_mean", [x for t in trajectories for x in t.invalid_action_retry_counts]),
    ):
        metrics[f"{prefix}/{suffix}"] = float(np.mean(values)) if values else 0.0
    metrics.update(action_distribution_metrics([s.action_idx for s in steps], prefix))
    return metrics


def apply_group_advantages(trajectories: Sequence[TrajectoryRecord], eps: float) -> Dict[str, float]:
    grouped: Dict[int, List[TrajectoryRecord]] = defaultdict(list)
    for traj in trajectories:
        grouped[int(traj.group_id)].append(traj)

    reward_stds: List[float] = []
    nonzero = 0
    for group in grouped.values():
        rewards = [traj.reward for traj in group]
        reward_stds.append(float(np.std(rewards)) if rewards else 0.0)
        advantages = compute_group_advantages(rewards, eps=eps)
        for traj, adv in zip(group, advantages):
            traj.advantage = float(adv)
            if abs(float(adv)) > eps:
                nonzero += 1
    denom = max(len(trajectories), 1)
    return {
        "train/group_reward_std": float(np.mean(reward_stds)) if reward_stds else 0.0,
        "train/nonzero_advantage_rate": float(nonzero / denom),
    }


def group_trajectories_by_id(trajectories: Sequence[TrajectoryRecord]) -> Dict[int, List[TrajectoryRecord]]:
    grouped: Dict[int, List[TrajectoryRecord]] = defaultdict(list)
    for traj in trajectories:
        grouped[int(traj.group_id)].append(traj)
    return grouped


def reward_std_for_group(group: Sequence[TrajectoryRecord]) -> float:
    rewards = [float(traj.reward) for traj in group]
    return float(np.std(rewards)) if rewards else 0.0


def select_mixed_reward_groups(
    trajectories: Sequence[TrajectoryRecord],
    group_size: int,
    *,
    target_groups: Optional[int] = None,
    min_std: float = 1e-8,
) -> Tuple[List[TrajectoryRecord], Dict[str, float]]:
    grouped = group_trajectories_by_id(trajectories)
    selected: List[TrajectoryRecord] = []
    candidate_groups = 0
    mixed_groups = 0
    selected_groups = 0
    skipped_constant_groups = 0
    skipped_incomplete_groups = 0
    target = None if target_groups is None else max(0, int(target_groups))

    for group_id in sorted(grouped):
        group = grouped[group_id]
        if len(group) != int(group_size):
            skipped_incomplete_groups += 1
            continue
        candidate_groups += 1
        if reward_std_for_group(group) <= float(min_std):
            skipped_constant_groups += 1
            continue
        mixed_groups += 1
        if target is None or selected_groups < target:
            selected.extend(group)
            selected_groups += 1

    metrics = {
        "candidate_groups": float(candidate_groups),
        "mixed_groups": float(mixed_groups),
        "selected_groups": float(selected_groups),
        "skipped_constant_groups": float(skipped_constant_groups),
        "skipped_incomplete_groups": float(skipped_incomplete_groups),
    }
    return selected, metrics


def offset_trajectory_group_ids(trajectories: Sequence[TrajectoryRecord], group_offset: int) -> None:
    if int(group_offset) == 0:
        return
    for traj in trajectories:
        new_group_id = int(traj.group_id) + int(group_offset)
        traj.group_id = new_group_id
        for step in traj.steps:
            step.group_id = new_group_id


def next_group_offset(trajectories: Sequence[TrajectoryRecord]) -> int:
    if not trajectories:
        return 0
    return max(int(traj.group_id) for traj in trajectories) + 1


def _global_stats_tensor(stream: EventStream) -> torch.Tensor:
    from agent_system.view_planner.encoder import GLOBAL_STATS_KEYS

    stats = extract_global_stats(stream)
    return torch.tensor([float(stats.get(key, 0.0)) for key in GLOBAL_STATS_KEYS], dtype=torch.float32)


def build_encoder_features(
    stream: EventStream,
    observation: str,
    goal: str,
    summarizer: EventWindowSummarizer,
    text_encoder: MiniLMTextEncoder,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    features = {
        "obs_embed": text_encoder.encode(observation).unsqueeze(0),
        "goal_embed": text_encoder.encode(goal).unsqueeze(0),
        "window_summary": summarizer.summarize(stream, env_idx=0).unsqueeze(0),
        "global_stats": _global_stats_tensor(stream).unsqueeze(0),
    }
    return {key: value.to(device) for key, value in features.items()}


def detach_feature_row(features: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    result: Dict[str, torch.Tensor] = {}
    for key, value in features.items():
        tensor = value.detach().cpu()
        if tensor.dim() > 1 and tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        result[key] = tensor
    return result


def select_planner_action(
    model: ViewPolicyModel,
    ref_model: ViewPolicyModel,
    encoder_features: Mapping[str, torch.Tensor],
    train_mode: str,
    temperature: float,
    greedy: bool,
) -> Tuple[int, Dict[str, torch.Tensor], float, torch.Tensor, float, bool]:
    with torch.no_grad():
        logits = model(encoder_features)
        ref_logits = ref_model(encoder_features)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        ref_log_probs = F.log_softmax(ref_logits, dim=-1)

        if greedy:
            action_idx = int(logits.argmax(dim=-1).item())
        else:
            sample_logits = logits / max(float(temperature), 1e-6)
            sample_probs = F.softmax(sample_logits, dim=-1)
            action_idx = int(torch.multinomial(sample_probs.squeeze(0), 1).item())

        old_logprob = float(log_probs[0, action_idx].item())
        entropy = float((-(probs * log_probs).sum(dim=-1))[0].item())
        argmax_changed = int(logits.argmax(dim=-1).item()) != int(ref_logits.argmax(dim=-1).item())

        if train_mode == "head":
            update_features = {"z_t": model.encode(encoder_features)}
        else:
            update_features = dict(encoder_features)

    return action_idx, detach_feature_row(update_features), old_logprob, ref_log_probs.squeeze(0).detach().cpu(), entropy, bool(argmax_changed)


def chat_task_policy_with_retries(
    args: argparse.Namespace,
    client: VLMModelClient,
    messages: List[Dict[str, Any]],
) -> Tuple[str, bool, int, Optional[int]]:
    retries = max(0, int(getattr(args, "policy_api_retries", 0)))
    sleep_sec = max(0.0, float(getattr(args, "policy_retry_sleep", 0.0)))

    response = ""
    prompt_tokens: Optional[int] = None
    for attempt in range(retries + 1):
        result = client.chat(
            messages,
            temperature=args.task_temperature,
            max_tokens=args.max_new_tokens,
        )
        result_prompt_tokens = response_usage_int(result, "prompt_tokens")
        if prompt_tokens is None and result_prompt_tokens is not None:
            prompt_tokens = result_prompt_tokens
        choices = result.get("choices", [])
        response = choices[0].get("message", {}).get("content", "") if choices else ""
        if response.strip():
            return response, False, attempt, prompt_tokens
        if attempt < retries and sleep_sec > 0.0:
            time.sleep(sleep_sec)
    return response, True, retries, prompt_tokens


def parse_task_policy_action(
    args: argparse.Namespace,
    client: Optional[VLMModelClient],
    prompt: str,
    image: Any,
    admissible: Sequence[str],
) -> Dict[str, Any]:
    if args.mock or client is None:
        action = choose_fallback_action(admissible)
        return {
            "model_output": as_llm_action(action),
            "raw_action": action,
            "action": action,
            "snapped": False,
            "parse_failed": False,
            "api_failed": False,
            "policy_api_retry_count": 0,
            "invalid_action_retry_count": 0,
            "policy_prompt_tokens": None,
            "policy_prompt_token_calls": None,
            "policy_admissible_commands": list(admissible),
        }

    image_b64 = encode_image_base64(image, max_side=args.vlm_image_max_side)
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
    ]
    messages = [{"role": "user", "content": content}]
    response, api_failed, policy_api_retry_count, prompt_tokens = chat_task_policy_with_retries(args, client, messages)
    parsed = parse_prediction(response)
    parse_failed = parsed is None
    raw_action = parsed.get("action") if parsed else choose_fallback_action(admissible)
    action = snap_to_admissible(raw_action, admissible)
    snapped = action.lower() != str(raw_action).strip().lower()

    invalid_action_retry_count = 0
    max_invalid_retries = max(0, int(getattr(args, "policy_invalid_action_retries", 0)))
    while snapped and invalid_action_retry_count < max_invalid_retries and not parse_failed:
        invalid_action_retry_count += 1
        admissible_list = ", ".join(admissible)
        retry_message = (
            f"Your previous action '{raw_action}' is not in the admissible actions list.\n"
            f"The admissible actions are: [{admissible_list}].\n"
            f"Please choose exactly one action from this list and output it within <action></action> tags."
        )
        retry_response, retry_api_failed, retry_api_retries, _retry_prompt_tokens = chat_task_policy_with_retries(
            args,
            client,
            [
                {"role": "user", "content": content},
                {"role": "assistant", "content": response},
                {"role": "user", "content": retry_message},
            ],
        )
        policy_api_retry_count += retry_api_retries
        if retry_api_failed:
            api_failed = True
            break
        retry_parsed = parse_prediction(retry_response)
        if retry_parsed is None:
            break
        retry_raw = retry_parsed.get("action", "")
        retry_action = snap_to_admissible(retry_raw, admissible)
        retry_snapped = retry_action.lower() != str(retry_raw).strip().lower()
        if not retry_snapped:
            raw_action = retry_raw
            action = retry_action
            snapped = False
            response = retry_response
            parse_failed = False
    return {
        "model_output": response,
        "raw_action": raw_action,
        "action": action,
        "snapped": snapped,
        "parse_failed": parse_failed,
        "api_failed": api_failed,
        "policy_api_retry_count": policy_api_retry_count,
        "invalid_action_retry_count": invalid_action_retry_count,
        "policy_prompt_tokens": int(prompt_tokens) if prompt_tokens is not None else None,
        "policy_prompt_token_calls": 1 if prompt_tokens is not None else None,
        "policy_admissible_commands": list(admissible),
    }


def make_env_args(
    args: argparse.Namespace,
    split: str,
    group_size: int,
    samples: int,
    seed: int,
    start_game_index: int = 0,
    run_full_split: bool = False,
) -> argparse.Namespace:
    env_args = copy.copy(args)
    env_args.split = split
    env_args.group_n = int(group_size)
    env_args.env_num = int(samples)
    env_args.seed = int(seed)
    env_args.start_game_index = int(start_game_index)
    env_args.run_full_split = bool(run_full_split)
    return env_args


def validate_group_gamefiles(
    trajectories: Sequence[TrajectoryRecord],
    group_size: int,
    behavior: str,
) -> List[TrajectoryRecord]:
    grouped: Dict[int, List[TrajectoryRecord]] = defaultdict(list)
    for traj in trajectories:
        grouped[traj.group_id].append(traj)
    keep_groups: set[int] = set()
    mismatches: List[str] = []
    for group_id, group in grouped.items():
        gamefiles = {traj.gamefile for traj in group}
        if len(group) != group_size or len(gamefiles) != 1:
            mismatches.append(f"group={group_id}, size={len(group)}, gamefiles={sorted(gamefiles)}")
        else:
            keep_groups.add(group_id)
    if mismatches and behavior == "error":
        raise RuntimeError("ALFWorld group_n did not produce same-task groups: " + "; ".join(mismatches[:5]))
    if mismatches and behavior == "skip":
        return [traj for traj in trajectories if traj.group_id in keep_groups]
    return list(trajectories)


def run_rollout_batch(
    args: argparse.Namespace,
    model: ViewPolicyModel,
    ref_model: ViewPolicyModel,
    client: Optional[VLMModelClient],
    compiler: OpticCompiler,
    summarizer: EventWindowSummarizer,
    text_encoder: MiniLMTextEncoder,
    device: torch.device,
    *,
    iteration: int,
    split: str,
    samples: int,
    group_size: int,
    greedy_planner: bool,
    seed: int,
    start_game_index: int = 0,
    run_full_split: bool = False,
    phi_annotator: Any = None,
    phi_enabled: bool = False,
    executor: Optional[ThreadPoolExecutor] = None,
) -> List[TrajectoryRecord]:
    env_args = make_env_args(args, split, group_size, samples, seed, start_game_index, run_full_split)
    manager = build_env_manager(env_args)
    try:
        obs, infos = manager.reset(kwargs=None)
        env_count = len(infos)
        streams = [EventStream(batch_size=1) for _ in range(env_count)]
        done = [False] * env_count
        trajectories: List[TrajectoryRecord] = []

        for env_idx, info in enumerate(infos):
            group_id = env_idx // max(1, group_size)
            group_slot = env_idx % max(1, group_size)
            gamefile = str(info.get("extra.gamefile", ""))
            trajectories.append(
                TrajectoryRecord(
                    trajectory_id=f"{split}_iter{iteration}_seed{seed}_env{env_idx}",
                    group_id=group_id,
                    group_slot=group_slot,
                    gamefile=gamefile,
                    task_type=task_type_from_gamefile(gamefile),
                    goal=manager.tasks[env_idx] if getattr(manager, "tasks", None) else "",
                    split=split,
                )
            )

        trajectories = validate_group_gamefiles(trajectories, group_size, args.group_mismatch if group_size > 1 else "skip")
        active_envs = {int(t.group_id) * group_size + int(t.group_slot) for t in trajectories}
        traj_by_env = {int(t.group_id) * group_size + int(t.group_slot): t for t in trajectories}

        for step_idx in range(args.max_steps):
            if all(done[env_idx] or env_idx not in active_envs for env_idx in range(env_count)):
                break

            jobs: List[Tuple[int, str, Any, List[str], Dict[str, Any]]] = []
            planner_records: Dict[int, PlannerStepRecord] = {}

            model.eval()
            ref_model.eval()
            for env_idx in range(env_count):
                if done[env_idx] or env_idx not in active_envs:
                    continue
                traj = traj_by_env[env_idx]
                observation = obs["anchor"][env_idx]
                admissible = policy_admissible_actions(infos[env_idx].get("admissible_commands", []))
                encoder_features = build_encoder_features(streams[env_idx], observation, traj.goal, summarizer, text_encoder, device)
                action_idx, update_features, old_logprob, ref_log_probs, entropy, argmax_changed = select_planner_action(
                    model,
                    ref_model,
                    encoder_features,
                    args.train_mode,
                    args.rollout_temperature,
                    greedy=greedy_planner,
                )
                view_action = get_action_by_index(action_idx)
                image, image_meta = render_planner_view(
                    compiler,
                    streams[env_idx],
                    view_action,
                    traj.public_steps,
                    observation,
                    traj.goal,
                    args.recent_trace_steps,
                )
                image_path = save_view_image(args.save_view_dir, env_idx, step_idx, image, args.save_view_every)
                image_meta["path"] = image_path
                prompt = build_view_prompt(
                    traj.goal,
                    observation,
                    admissible,
                    args.recent_trace_steps,
                    traj.public_steps,
                    task_history_format=args.task_history_format,
                )
                planner_records[env_idx] = PlannerStepRecord(
                    features=update_features,
                    action_idx=action_idx,
                    old_logprob=old_logprob,
                    ref_log_probs=ref_log_probs,
                    rollout_entropy=entropy,
                    argmax_changed=argmax_changed,
                    group_id=traj.group_id,
                    episode_id=traj.trajectory_id,
                    step_idx=step_idx,
                )
                jobs.append((env_idx, prompt, image, admissible, image_meta))

            def run_policy(job: Tuple[int, str, Any, List[str], Dict[str, Any]]) -> Tuple[int, Dict[str, Any]]:
                env_idx, prompt, image, admissible, image_meta = job
                policy_record = parse_task_policy_action(args, client, prompt, image, admissible)
                policy_record["prompt"] = prompt
                policy_record["view_image_metadata"] = image_meta
                return env_idx, policy_record

            step_policy_records: Dict[int, Dict[str, Any]] = {}
            if executor is None:
                for job in jobs:
                    env_idx, policy_record = run_policy(job)
                    step_policy_records[env_idx] = policy_record
            else:
                for env_idx, policy_record in executor.map(run_policy, jobs):
                    step_policy_records[env_idx] = policy_record

            llm_actions: List[str] = []
            for env_idx in range(env_count):
                if done[env_idx] or env_idx not in active_envs:
                    llm_actions.append(as_llm_action("look"))
                    continue
                record = step_policy_records.get(env_idx)
                if record is None:
                    fallback = choose_fallback_action(policy_admissible_actions(infos[env_idx].get("admissible_commands", [])))
                    record = {
                        "model_output": as_llm_action(fallback),
                        "raw_action": fallback,
                        "action": fallback,
                        "snapped": False,
                        "parse_failed": True,
                        "api_failed": True,
                        "policy_api_retry_count": 0,
                        "invalid_action_retry_count": 0,
                        "policy_prompt_tokens": None,
                        "policy_prompt_token_calls": None,
                        "prompt": "",
                        "policy_admissible_commands": policy_admissible_actions(infos[env_idx].get("admissible_commands", [])),
                        "view_image_metadata": {},
                    }
                    step_policy_records[env_idx] = record
                llm_actions.append(as_llm_action(record["action"]))

            next_obs, rewards, dones_np, infos = manager.step(llm_actions)
            dones_bool = [bool(x) for x in dones_np]

            for env_idx in range(env_count):
                if done[env_idx] or env_idx not in active_envs:
                    continue
                traj = traj_by_env[env_idx]
                policy_record = step_policy_records.get(env_idx, {})
                planner_record = planner_records[env_idx]
                valid = bool(infos[env_idx].get("is_action_valid", True))
                won = bool(infos[env_idx].get("won", False))
                step_payload = {
                    "observation": obs["anchor"][env_idx],
                    "task_goal": traj.goal,
                    "prompt": policy_record.get("prompt", ""),
                    "view_action_idx": planner_record.action_idx,
                    "view_action": view_action_to_dict(get_action_by_index(planner_record.action_idx)),
                    "action": policy_record.get("action", ""),
                    "raw_action": policy_record.get("raw_action", ""),
                    "model_output": policy_record.get("model_output", ""),
                    "result": next_obs["anchor"][env_idx],
                    "env_reward": float(rewards[env_idx]),
                    "done": dones_bool[env_idx],
                    "won": won,
                    "valid_action_tag": not bool(policy_record.get("parse_failed", False)),
                    "is_action_valid": valid,
                    "snapped_action": bool(policy_record.get("snapped", False)),
                    "parse_failed": bool(policy_record.get("parse_failed", False)),
                    "api_failed": bool(policy_record.get("api_failed", False)),
                    "policy_api_retry_count": int(policy_record.get("policy_api_retry_count", 0)),
                    "invalid_action_retry_count": int(policy_record.get("invalid_action_retry_count", 0)),
                    "policy_prompt_tokens": policy_record.get("policy_prompt_tokens"),
                    "policy_prompt_token_calls": policy_record.get("policy_prompt_token_calls"),
                    "admissible_commands": infos[env_idx].get("admissible_commands", []),
                    "policy_admissible_commands": policy_record.get("policy_admissible_commands", []),
                    "view_image_metadata": policy_record.get("view_image_metadata", {}),
                }
                traj.steps.append(planner_record)
                traj.public_steps.append(step_payload)
                traj.valid_flags.append(float(valid))
                traj.snapped_flags.append(float(policy_record.get("snapped", False)))
                traj.parse_failed_flags.append(float(policy_record.get("parse_failed", False)))
                traj.api_failed_flags.append(float(policy_record.get("api_failed", False)))
                traj.policy_api_retry_counts.append(float(policy_record.get("policy_api_retry_count", 0)))
                traj.invalid_action_retry_counts.append(float(policy_record.get("invalid_action_retry_count", 0)))
                _append_step_to_stream(
                    streams[env_idx],
                    step_payload,
                    len(traj.public_steps) - 1,
                    annotator=phi_annotator if phi_enabled else None,
                )
                if dones_bool[env_idx]:
                    done[env_idx] = True
                    traj.won = won
                    traj.finished = True
                    traj.num_steps = len(traj.steps)
            obs = next_obs

        for traj in trajectories:
            traj.num_steps = len(traj.steps)
            traj.finished = bool(traj.finished)
            traj.reward = float(args.success_reward if traj.won else 0.0)
        return trajectories
    finally:
        manager.close()


def collect_training_rollouts(
    args: argparse.Namespace,
    model: ViewPolicyModel,
    ref_model: ViewPolicyModel,
    client: Optional[VLMModelClient],
    compiler: OpticCompiler,
    summarizer: EventWindowSummarizer,
    text_encoder: MiniLMTextEncoder,
    device: torch.device,
    *,
    iteration: int,
    seed: int,
    phi_annotator: Any = None,
    phi_enabled: bool = False,
    executor: Optional[ThreadPoolExecutor] = None,
) -> Tuple[List[TrajectoryRecord], Dict[str, float]]:
    if not args.dynamic_group_filter:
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
            split="train",
            samples=args.samples_per_iteration,
            group_size=args.group_size,
            greedy_planner=False,
            seed=seed,
            phi_annotator=phi_annotator,
            phi_enabled=phi_enabled,
            executor=executor,
        )
        return trajectories, {"train/filter_enabled": 0.0}

    target_groups = max(1, int(args.samples_per_iteration))
    group_size = max(1, int(args.group_size))
    max_batches = max(1, int(args.mixed_group_max_batches))
    batch_samples = max(1, int(args.samples_per_iteration))

    kept: List[TrajectoryRecord] = []
    first_batch: List[TrajectoryRecord] = []
    group_offset = 0
    candidate_groups = 0.0
    mixed_groups = 0.0
    selected_groups = 0.0
    skipped_constant_groups = 0.0
    skipped_incomplete_groups = 0.0
    raw_episodes = 0
    raw_wins: List[float] = []
    batches_run = 0

    for batch_idx in range(max_batches):
        batch_seed = int(seed) + batch_idx * batch_samples
        batch = run_rollout_batch(
            args,
            model,
            ref_model,
            client,
            compiler,
            summarizer,
            text_encoder,
            device,
            iteration=iteration,
            split="train",
            samples=batch_samples,
            group_size=group_size,
            greedy_planner=False,
            seed=batch_seed,
            phi_annotator=phi_annotator,
            phi_enabled=phi_enabled,
            executor=executor,
        )
        batches_run += 1
        if not first_batch:
            first_batch = list(batch)

        offset_trajectory_group_ids(batch, group_offset)
        group_offset += next_group_offset(batch)
        raw_episodes += len(batch)
        raw_wins.extend(float(traj.won) for traj in batch)

        remaining_groups = target_groups - int(selected_groups)
        selected, stats = select_mixed_reward_groups(
            batch,
            group_size,
            target_groups=remaining_groups,
            min_std=args.mixed_group_min_std,
        )
        kept.extend(selected)
        candidate_groups += stats["candidate_groups"]
        mixed_groups += stats["mixed_groups"]
        selected_groups += stats["selected_groups"]
        skipped_constant_groups += stats["skipped_constant_groups"]
        skipped_incomplete_groups += stats["skipped_incomplete_groups"]

        if selected_groups >= target_groups:
            break

    fallback_used = 0.0
    if kept:
        trajectories = kept
    else:
        trajectories = first_batch
        fallback_used = 1.0

    kept_wins = [float(traj.won) for traj in trajectories]
    metrics = {
        "train/filter_enabled": 1.0,
        "train/filter_batches": float(batches_run),
        "train/filter_target_groups": float(target_groups),
        "train/filter_candidate_groups": float(candidate_groups),
        "train/filter_mixed_groups": float(mixed_groups),
        "train/filter_selected_groups": float(selected_groups),
        "train/filter_skipped_constant_groups": float(skipped_constant_groups),
        "train/filter_skipped_incomplete_groups": float(skipped_incomplete_groups),
        "train/filter_raw_episodes": float(raw_episodes),
        "train/filter_kept_episodes": float(len(trajectories)),
        "train/filter_raw_success": float(np.mean(raw_wins)) if raw_wins else 0.0,
        "train/filter_kept_success": float(np.mean(kept_wins)) if kept_wins else 0.0,
        "train/filter_fallback_used": fallback_used,
    }
    return trajectories, metrics


def serializable_rollouts(trajectories: Sequence[TrajectoryRecord]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for traj in trajectories:
        rows.append(
            {
                "trajectory_id": traj.trajectory_id,
                "group_id": traj.group_id,
                "group_slot": traj.group_slot,
                "gamefile": traj.gamefile,
                "task_type": traj.task_type,
                "goal": traj.goal,
                "split": traj.split,
                "won": traj.won,
                "reward": traj.reward,
                "advantage": traj.advantage,
                "finished": traj.finished,
                "num_steps": traj.num_steps,
                "steps": traj.public_steps,
            }
        )
    return rows


def flatten_steps(trajectories: Sequence[TrajectoryRecord]) -> List[Tuple[PlannerStepRecord, float]]:
    return [(step, float(traj.advantage)) for traj in trajectories for step in traj.steps]


def collate_step_batch(items: Sequence[Tuple[PlannerStepRecord, float]], device: torch.device) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    first_features = items[0][0].features
    keys = tuple(first_features.keys())
    batch = {
        key: torch.stack([step.features[key] for step, _ in items], dim=0).to(device)
        for key in keys
    }
    action_indices = torch.tensor([step.action_idx for step, _ in items], dtype=torch.long, device=device)
    old_logprobs = torch.tensor([step.old_logprob for step, _ in items], dtype=torch.float32, device=device)
    advantages = torch.tensor([adv for _, adv in items], dtype=torch.float32, device=device)
    ref_log_probs = torch.stack([step.ref_log_probs for step, _ in items], dim=0).to(device)
    return batch, action_indices, old_logprobs, advantages, ref_log_probs


def update_model_from_rollouts(
    model: ViewPolicyModel,
    trajectories: Sequence[TrajectoryRecord],
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    steps = flatten_steps(trajectories)
    if not steps:
        return {
            "update/total_loss": 0.0,
            "update/policy_loss": 0.0,
            "update/kl_to_d1": 0.0,
            "update/entropy": 0.0,
            "update/clip_fraction": 0.0,
            "update/steps": 0.0,
        }

    accum: Dict[str, float] = defaultdict(float)
    count = 0
    model.train()
    for _ in range(max(1, args.update_epochs)):
        random.shuffle(steps)
        for start in range(0, len(steps), max(1, args.update_batch_size)):
            chunk = steps[start:start + max(1, args.update_batch_size)]
            batch, action_indices, old_logprobs, advantages, ref_log_probs = collate_step_batch(chunk, device)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device, args.amp):
                logits = model(batch)
                loss, metrics = grpo_loss(
                    logits=logits,
                    action_indices=action_indices,
                    old_logprobs=old_logprobs,
                    advantages=advantages,
                    ref_log_probs=ref_log_probs,
                    clip_eps=args.clip_eps,
                    kl_coef=args.kl_coef,
                    entropy_coef=args.entropy_coef,
                )
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.max_grad_norm)
                optimizer.step()
            n = len(chunk)
            count += n
            for key, value in metrics.items():
                accum[key] += float(value) * n

    denom = max(count, 1)
    result = {f"update/{key}": value / denom for key, value in accum.items()}
    result["update/steps"] = float(len(steps))
    return result


def make_scheduler(optimizer: torch.optim.Optimizer, args: argparse.Namespace) -> Optional[Any]:
    if args.lr_schedule == "none":
        return None
    if args.lr_schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(args.iterations)),
            eta_min=float(args.lr) * float(args.min_lr_ratio),
        )
    raise ValueError(f"Unknown lr schedule: {args.lr_schedule}")


def wait_for_model_ready(
    client: VLMModelClient,
    role: str,
    timeout_sec: float,
    interval_sec: float,
) -> None:
    deadline = time.time() + max(0.0, float(timeout_sec))
    interval = max(0.0, float(interval_sec))

    while True:
        available = client.list_models()
        if available:
            if client.model_name in available:
                return
            if len(available) == 1:
                resolved = available[0]
                print(
                    f"[WARN] {role} model id '{client.model_name}' not found; "
                    f"using the only available id '{resolved}' instead."
                )
                client.model_name = resolved
                return

            print(f"[ERROR] {role} model id not found: {client.model_name}", file=sys.stderr)
            print(f"[ERROR] Available model ids from {client.api_base}:", file=sys.stderr)
            for model_id in available:
                print(f"  - {model_id}", file=sys.stderr)
            raise SystemExit(1)

        if time.time() >= deadline:
            raise RuntimeError(
                f"{role} model endpoint was not ready after {timeout_sec:.1f}s: "
                f"{client.api_base}/models"
            )
        if interval > 0.0:
            time.sleep(interval)


def prepare_runtime(args: argparse.Namespace) -> Tuple[Optional[VLMModelClient], Any, bool, Optional[ThreadPoolExecutor]]:
    alfworld_data = Path(args.alfworld_data).expanduser().resolve()
    os.environ["ALFWORLD_DATA"] = str(alfworld_data)
    missing = _check_alfworld_data(alfworld_data)
    if missing:
        lines = "\n".join(f"  missing: {path}" for path in missing)
        raise FileNotFoundError(f"ALFWORLD_DATA is incomplete or wrong:\n{lines}")

    if args.disable_recent_trace:
        args.recent_trace_steps = 0
    args.recent_trace_steps = max(0, int(args.recent_trace_steps))

    if args.mock and args.phi_backend != "none":
        print("mock rollout requested; disabling phi backend for smoke testing")
        args.phi_backend = "none"

    if args.phi_backend in {"api", "vllm"}:
        if not args.phi_api_base:
            args.phi_api_base = args.api_base
        if not args.phi_model_name:
            args.phi_model_name = args.qwen_model_path

    client: Optional[VLMModelClient] = None
    if not args.mock:
        client = VLMModelClient(api_base=args.api_base, model_name=args.model_name, timeout=args.timeout)
        if args.allow_unverified_models:
            validate_model_id(client, "main")
        else:
            wait_for_model_ready(client, "main", args.model_ready_timeout, args.model_ready_interval)
        args.model_name = client.model_name
        if args.phi_backend in {"api", "vllm"}:
            phi_client = VLMModelClient(api_base=args.phi_api_base, model_name=args.phi_model_name, timeout=args.phi_timeout)
            if args.allow_unverified_models:
                validate_model_id(phi_client, "phi")
            else:
                wait_for_model_ready(phi_client, "phi", args.model_ready_timeout, args.model_ready_interval)
            args.phi_model_name = phi_client.model_name

    phi_annotator, phi_enabled = _build_phi_annotator(args)
    executor = None
    if not args.mock and args.api_concurrency > 1:
        executor = ThreadPoolExecutor(max_workers=args.api_concurrency, thread_name_prefix="memcompiler-grpo-api")
    return client, phi_annotator, phi_enabled, executor


def final_cleanup(executor: Optional[ThreadPoolExecutor]) -> None:
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)
    try:
        import ray

        ray.shutdown()
    except Exception:
        pass


def main() -> int:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.save_view_dir is not None:
        args.save_view_dir.mkdir(parents=True, exist_ok=True)

    model_checkpoint, ref_checkpoint = resolve_policy_checkpoint_paths(args)
    start_iteration = resolve_start_iteration(args)
    if start_iteration > int(args.iterations):
        raise ValueError(f"start_iteration={start_iteration} is greater than --iterations={args.iterations}")

    model = build_model_from_checkpoint(model_checkpoint, device, args)
    ref_args = copy.copy(args)
    ref_model = build_model_from_checkpoint(ref_checkpoint, device, ref_args)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    trainable = set_trainable_parameters(model, args.train_mode)
    if not trainable:
        raise RuntimeError(f"No trainable parameters for train_mode={args.train_mode}")
    optimizer = torch.optim.AdamW([param for _, param in trainable], lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, args)
    scaler = make_grad_scaler(enabled=(args.amp == "fp16" and device.type == "cuda"))
    optimizer_restored = False
    scheduler_restored = False
    scaler_restored = False
    if args.resume_checkpoint is not None:
        if not args.no_resume_optimizer:
            optimizer_restored = load_optimizer_state_from_checkpoint(optimizer, args.resume_checkpoint)
        scheduler_restored = load_scheduler_state_from_checkpoint(scheduler, args.resume_checkpoint)
        scaler_restored = load_scaler_state_from_checkpoint(scaler, args.resume_checkpoint)

    logger = WandbLogger(args)
    client: Optional[VLMModelClient] = None
    executor: Optional[ThreadPoolExecutor] = None
    metrics_path = args.output_dir / "metrics.jsonl"
    best_score: Optional[float] = checkpoint_metric_score(args.output_dir / "best.pt")
    compiler = OpticCompiler()
    summarizer = EventWindowSummarizer(window_size=8, output_dim=128, channel=args.window_summary_channel)
    text_encoder = MiniLMTextEncoder()

    print(f"device={device}, train_mode={args.train_mode}, trainable_tensors={len(trainable)}")
    print(f"init_checkpoint={args.init_checkpoint}")
    print(f"model_checkpoint={model_checkpoint}")
    print(f"ref_checkpoint={ref_checkpoint}")
    print(f"resume_checkpoint={args.resume_checkpoint}")
    print(f"start_iteration={start_iteration}, end_iteration={args.iterations}")
    print(f"optimizer_restored={optimizer_restored}, scheduler_restored={scheduler_restored}, scaler_restored={scaler_restored}")
    print(f"output_dir={args.output_dir}")
    print(f"samples_per_iteration={args.samples_per_iteration}, group_size={args.group_size}")
    print(f"wandb={'on' if args.wandb else 'off'}")

    try:
        client, phi_annotator, phi_enabled, executor = prepare_runtime(args)
        for iteration in range(start_iteration, args.iterations + 1):
            start_time = time.time()
            train_seed = args.seed + (iteration - 1) * max(1, args.samples_per_iteration)
            trajectories, filter_metrics = collect_training_rollouts(
                args,
                model,
                ref_model,
                client,
                compiler,
                summarizer,
                text_encoder,
                device,
                iteration=iteration,
                seed=train_seed,
                phi_annotator=phi_annotator,
                phi_enabled=phi_enabled,
                executor=executor,
            )
            advantage_metrics = apply_group_advantages(trajectories, args.advantage_eps)
            update_metrics = update_model_from_rollouts(model, trajectories, optimizer, scaler, device, args)
            if scheduler is not None:
                scheduler.step()

            train_metrics = rollout_summary_metrics(trajectories, "train")
            metrics: Dict[str, float] = {
                "iteration": float(iteration),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "elapsed_sec": float(time.time() - start_time),
                "resume/start_iteration": float(start_iteration),
                **filter_metrics,
                **train_metrics,
                **advantage_metrics,
                **update_metrics,
            }

            run_validation = args.val_every > 0 and args.val_games > 0 and iteration % args.val_every == 0
            best_candidate = train_metrics.get("train/success", 0.0)
            if run_validation:
                val_trajectories = run_rollout_batch(
                    args,
                    model,
                    ref_model,
                    client,
                    compiler,
                    summarizer,
                    text_encoder,
                    device,
                    iteration=iteration,
                    split=args.val_split,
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
                val_metrics = rollout_summary_metrics(val_trajectories, "val")
                metrics.update(val_metrics)
                best_candidate = val_metrics.get("val/success", 0.0)

            if best_score is None or best_candidate >= best_score:
                best_score = best_candidate
                save_grpo_checkpoint(args.output_dir / "best.pt", model, optimizer, scheduler, scaler, args, iteration, metrics)

            save_grpo_checkpoint(args.output_dir / f"grpo_iter_{iteration}.pt", model, optimizer, scheduler, scaler, args, iteration, metrics)
            if args.save_rollouts:
                write_jsonl(args.output_dir / f"rollouts_iter_{iteration}.jsonl", serializable_rollouts(trajectories))
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            logger.log(metrics, step=iteration)
            if iteration % max(1, args.print_every) == 0:
                print(json.dumps(metrics, ensure_ascii=False))

        save_grpo_checkpoint(args.output_dir / "final.pt", model, optimizer, scheduler, scaler, args, args.iterations, {})
        write_json(args.output_dir / "run_config.json", jsonable(vars(args)))
        return 0
    finally:
        logger.finish()
        final_cleanup(executor)


if __name__ == "__main__":
    raise SystemExit(main())
