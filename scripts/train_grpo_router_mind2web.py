#!/usr/bin/env python3
"""Grouped GRPO training for the MemPrism Router on Mind2Web replay.

Mind2Web is a teacher-forced replay benchmark: the next page snapshot and the
event appended to the ``EventStream`` always come from the human trajectory,
whatever the task policy predicts. The Router still changes the task policy's
input at every step, because it selects which relational view of the history is
rendered, so per-step action correctness is a genuine function of the Router's
choices.

This trainer samples ``--group-size`` view-action trajectories per task,
replays each one, scores it with a trajectory return derived from step-level
correctness, normalizes the returns within the task group, and applies the same
clipped GRPO objective as the ALFWorld stage. Only the Router is updated; the
task policy, Phi, Composer, and Render stay frozen.

Because transitions are teacher-forced, this optimizes view selection under the
state distribution of the human trajectories rather than closed-loop web
control.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.environments.env_package.mind2web.data import load_index_parquet  # noqa: E402
from agent_system.environments.env_package.mind2web.replay_env import (  # noqa: E402
    Mind2WebReplayEnv,
    parse_model_action,
)
from agent_system.event_stream.event_stream import EventStream  # noqa: E402
from agent_system.view_compiler.compiler import OpticCompiler  # noqa: E402
from agent_system.view_compiler.view_types import (  # noqa: E402
    CHECKPOINT_SCHEMA_VERSION,
    VIEW_ACTION_SCHEMA_VERSION,
    get_action_by_index,
    get_action_space_fingerprint,
    view_action_to_dict,
)
from agent_system.view_planner.encoder import (  # noqa: E402
    EventWindowSummarizer,
    MiniLMTextEncoder,
)
from agent_system.view_planner.training.joint_trainer import (  # noqa: E402
    action_index_to_factors,
)

# The rollout pieces are reused from the Mind2Web evaluator so training and
# evaluation build the same prompts, views, and events.
from scripts.evaluate_memcompiler_planner_mind2web import (  # noqa: E402
    _append_expert_event,
    _expert_action_for_step,
    _global_stats_tensor,
    _gold_mock_action,
    build_task_messages,
    build_task_prompt_text,
    load_policy_model,
    render_planner_view,
)
from scripts.evaluate_optical_view_vs_text_mind2web import (  # noqa: E402
    VLMModelClient,
    _build_phi_annotator,
    encode_image_base64,
)
from scripts.train_grpo_planner_alfworld import (  # noqa: E402
    amp_context,
    compute_group_advantages,
    grpo_loss,
    make_grad_scaler,
    set_trainable_parameters,
)
from scripts.train_memcompiler_view_planner import ViewPolicyModel, load_torch  # noqa: E402


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass
class RouterStepRecord:
    """One Router decision inside a sampled replay trajectory."""

    features: Dict[str, torch.Tensor]
    action_idx: int
    old_logprob: float
    ref_log_probs: torch.Tensor
    rollout_entropy: float
    argmax_changed: bool
    group_id: int
    trajectory_id: str
    step_idx: int
    is_correct: bool


@dataclass
class ReplayTrajectory:
    """One sampled replay of a single Mind2Web task."""

    trajectory_id: str
    group_id: int
    group_slot: int
    split: str
    goal: str
    steps: List[RouterStepRecord] = field(default_factory=list)
    public_steps: List[Dict[str, Any]] = field(default_factory=list)
    num_correct_steps: int = 0
    total_steps: int = 0
    won: bool = False
    parse_failures: int = 0
    invalid_refs: int = 0
    reward: float = 0.0
    advantage: float = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the MemPrism Router with grouped GRPO on Mind2Web replay.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--mind2web-data", type=Path, required=True)
    parser.add_argument("--index-parquet", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/memprism_router_mind2web_grpo"),
    )

    parser.add_argument(
        "--router-checkpoint",
        "--init-checkpoint",
        dest="init_checkpoint",
        type=Path,
        required=True,
        help="D1 (SFT) checkpoint used as the initial policy.",
    )
    parser.add_argument(
        "--ref-checkpoint",
        type=Path,
        default=None,
        help="Frozen reference policy for the KL term. Defaults to --router-checkpoint.",
    )
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--no-resume-optimizer", action="store_true")

    # Rollout shape.
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--tasks-per-iteration", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Cap on replay steps per trajectory; 0 replays the full trajectory.",
    )
    parser.add_argument("--rollout-temperature", type=float, default=1.0)

    # Reward shaping.
    parser.add_argument(
        "--reward",
        choices=["action_accuracy", "episode_success", "mixed"],
        default="action_accuracy",
        help="Trajectory return: mean step correctness, exact episode success, or "
        "action_accuracy + episode_success_coef * success.",
    )
    parser.add_argument("--episode-success-coef", type=float, default=0.5)

    # Optimization. Defaults mirror the ALFWorld GRPO stage.
    parser.add_argument(
        "--train-mode", choices=["head", "encoder_head", "planner"], default="planner"
    )
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.003)
    parser.add_argument("--update-epochs", type=int, default=1)
    parser.add_argument("--update-batch-size", type=int, default=512)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--advantage-eps", type=float, default=1e-8)
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="none")

    # Frozen task policy.
    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use gold actions instead of calling the task policy.",
    )

    # Frozen Phi event extractor, matching the evaluator's options.
    parser.add_argument(
        "--phi-backend", choices=["none", "qwen", "api", "vllm"], default="none"
    )
    parser.add_argument("--qwen-model-path", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--phi-api-base", default="http://localhost:8001/v1")
    parser.add_argument("--phi-model-name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--phi-max-new-tokens", type=int, default=1024)
    parser.add_argument("--phi-timeout", type=int, default=300)

    # Router feature contract.
    parser.add_argument(
        "--router-device", "--planner-device", dest="router_device", default="cpu"
    )
    parser.add_argument(
        "--window-summary-channel",
        choices=["legacy", "action_frequency"],
        default="action_frequency",
    )
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--recent-trace-steps", type=int, default=2)
    parser.add_argument("--vlm-image-max-side", type=int, default=672)

    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--save-rollouts", action="store_true")
    parser.add_argument("--print-every", type=int, default=1)

    args = parser.parse_args()
    if args.ref_checkpoint is None:
        args.ref_checkpoint = args.init_checkpoint
    return args


# ---------------------------------------------------------------------------
# Router action sampling
# ---------------------------------------------------------------------------


def build_router_features(
    stream: EventStream,
    observation: str,
    goal: str,
    summarizer: EventWindowSummarizer,
    text_encoder: MiniLMTextEncoder,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Build the four Router input channels for the current decision point."""
    features = {
        "obs_embed": text_encoder.encode(observation).unsqueeze(0),
        "goal_embed": text_encoder.encode(goal).unsqueeze(0),
        "window_summary": summarizer.summarize(stream, env_idx=0).unsqueeze(0),
        "global_stats": _global_stats_tensor(stream).unsqueeze(0),
    }
    return {key: value.to(device) for key, value in features.items()}


def sample_router_action(
    model: ViewPolicyModel,
    ref_model: ViewPolicyModel,
    features: Mapping[str, torch.Tensor],
    temperature: float,
    greedy: bool,
) -> Tuple[int, float, torch.Tensor, float, bool]:
    """Sample one of the 144 view actions and record what the update needs."""
    with torch.no_grad():
        logits = model(features)
        ref_logits = ref_model(features)
        log_probs = F.log_softmax(logits, dim=-1)
        ref_log_probs = F.log_softmax(ref_logits, dim=-1)

        greedy_idx = int(logits.argmax(dim=-1).item())
        if greedy:
            action_idx = greedy_idx
        else:
            sample_probs = F.softmax(logits / max(float(temperature), 1e-6), dim=-1)
            action_idx = int(torch.multinomial(sample_probs.squeeze(0), 1).item())

        old_logprob = float(log_probs[0, action_idx].item())
        entropy = float(-(log_probs.exp() * log_probs).sum(dim=-1).mean().item())

    return (
        action_idx,
        old_logprob,
        ref_log_probs.detach().cpu(),
        entropy,
        action_idx != greedy_idx,
    )


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------


def trajectory_return(trajectory: ReplayTrajectory, args: argparse.Namespace) -> float:
    """Scalar return for one replay."""
    total = max(int(trajectory.total_steps), 1)
    accuracy = float(trajectory.num_correct_steps) / float(total)
    success = 1.0 if trajectory.won else 0.0
    if args.reward == "action_accuracy":
        return accuracy
    if args.reward == "episode_success":
        return success
    return accuracy + float(args.episode_success_coef) * success


def replay_one_trajectory(
    *,
    env: Mind2WebReplayEnv,
    episode_index: int,
    model: ViewPolicyModel,
    ref_model: ViewPolicyModel,
    compiler: OpticCompiler,
    summarizer: EventWindowSummarizer,
    text_encoder: MiniLMTextEncoder,
    device: torch.device,
    client: Optional[VLMModelClient],
    phi_annotator: Optional[Any],
    args: argparse.Namespace,
    group_id: int,
    group_slot: int,
    greedy: bool = False,
) -> ReplayTrajectory:
    """Replay one Mind2Web task once with sampled view actions."""
    observation, info = env.reset(index=episode_index)
    trajectory_id = str(info["trajectory_id"])
    split = str(info["split"])
    goal = str(env.current_task.get("confirmed_task") or "") if env.current_task else ""

    trajectory = ReplayTrajectory(
        trajectory_id=trajectory_id,
        group_id=group_id,
        group_slot=group_slot,
        split=split,
        goal=goal,
    )

    stream = EventStream(batch_size=1)
    expert_history: List[Dict[str, Any]] = []
    final_info: Optional[Dict[str, Any]] = None

    while True:
        current_info = env.current_info()
        step_idx = int(current_info["step_idx"])
        if args.max_steps and step_idx >= args.max_steps:
            break

        features = build_router_features(
            stream, observation, goal, summarizer, text_encoder, device
        )
        action_idx, old_logprob, ref_log_probs, entropy, argmax_changed = sample_router_action(
            model, ref_model, features, args.rollout_temperature, greedy
        )
        view_action = get_action_by_index(action_idx)
        view_action_dict = view_action_to_dict(view_action)

        image, image_meta = render_planner_view(
            compiler, stream, view_action, observation, goal
        )
        image_b64 = encode_image_base64(image, max_side=args.vlm_image_max_side)
        prompt_text = build_task_prompt_text(
            goal=goal,
            observation=observation,
            html_field=str(current_info["snapshot"].html_field_used),
            step_idx=step_idx,
            expert_history=expert_history,
            history_length=args.history_length,
            recent_trace_steps=args.recent_trace_steps,
            view_action=view_action_dict,
        )
        messages = build_task_messages(prompt_text, image_b64)

        if args.mock:
            parsed_action = _gold_mock_action(current_info)
        elif client is None:
            raise ValueError("client is required unless --mock is set")
        else:
            result = client.chat(
                messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                stop=["</action>"],
            )
            choices = result.get("choices", []) if isinstance(result, Mapping) else []
            response_text = (
                choices[0].get("message", {}).get("content", "") if choices else ""
            )
            parsed_action = parse_model_action(response_text)

        before_step_raw = (
            env.current_steps[step_idx] if 0 <= step_idx < len(env.current_steps) else None
        )
        after_step_raw = (
            env.current_steps[step_idx + 1]
            if 0 <= step_idx + 1 < len(env.current_steps)
            else None
        )
        gold_action = dict(current_info["gold_action"])
        expert_action = _expert_action_for_step(env.current_task or {}, step_idx, gold_action)

        next_observation, _reward, done, step_info = env.step(parsed_action)
        final_info = step_info

        trajectory.steps.append(
            RouterStepRecord(
                features={key: value.detach().cpu() for key, value in features.items()},
                action_idx=action_idx,
                old_logprob=old_logprob,
                ref_log_probs=ref_log_probs,
                rollout_entropy=entropy,
                argmax_changed=argmax_changed,
                group_id=group_id,
                trajectory_id=trajectory_id,
                step_idx=step_idx,
                is_correct=bool(step_info["is_correct"]),
            )
        )
        if args.save_rollouts:
            trajectory.public_steps.append(
                {
                    "step_idx": step_idx,
                    "view_action_idx": action_idx,
                    "view_action": view_action_dict,
                    "is_correct": bool(step_info["is_correct"]),
                    "parse_failed": bool(step_info["parse_failed"]),
                    "invalid_ref": bool(step_info["invalid_ref"]),
                    "view_image_metadata": image_meta,
                }
            )
        trajectory.parse_failures += int(bool(step_info["parse_failed"]))
        trajectory.invalid_refs += int(bool(step_info["invalid_ref"]))

        # The event written to memory is the expert action, not the prediction.
        result_observation = next_observation if next_observation else "(episode end)"
        expert_history.append(
            {
                "step_idx": step_idx,
                "observation": observation,
                "expert_action": expert_action,
                "result": result_observation,
            }
        )
        _append_expert_event(
            stream,
            step_idx=step_idx,
            observation=observation,
            expert_action=expert_action,
            gold_action=gold_action,
            before_step=before_step_raw,
            after_step=after_step_raw,
            result=result_observation,
            annotator=phi_annotator,
        )

        if done:
            break
        observation = next_observation

    if final_info is not None:
        trajectory.num_correct_steps = int(final_info.get("num_correct_steps", 0))
        trajectory.total_steps = int(final_info.get("total_steps", 0))
        trajectory.won = bool(final_info.get("won", False))
    trajectory.reward = trajectory_return(trajectory, args)
    return trajectory


def collect_group(
    *,
    env: Mind2WebReplayEnv,
    episode_index: int,
    group_id: int,
    args: argparse.Namespace,
    **rollout_kwargs: Any,
) -> List[ReplayTrajectory]:
    """Sample --group-size replays of the same task.

    The replay environment holds one task at a time, so the group is collected
    sequentially; each replay resets the environment to the same task index.
    """
    return [
        replay_one_trajectory(
            env=env,
            episode_index=episode_index,
            group_id=group_id,
            group_slot=slot,
            args=args,
            greedy=False,
            **rollout_kwargs,
        )
        for slot in range(args.group_size)
    ]


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------


def apply_group_advantages(
    trajectories: Sequence[ReplayTrajectory], eps: float
) -> Dict[str, float]:
    """Normalize returns inside each task group."""
    groups: Dict[int, List[ReplayTrajectory]] = defaultdict(list)
    for trajectory in trajectories:
        groups[trajectory.group_id].append(trajectory)

    nonzero = 0
    constant_groups = 0
    for group in groups.values():
        advantages = compute_group_advantages([t.reward for t in group], eps=eps)
        if all(abs(value) <= eps for value in advantages):
            constant_groups += 1
        for trajectory, advantage in zip(group, advantages):
            trajectory.advantage = advantage
            nonzero += int(abs(advantage) > eps)

    return {
        "train/groups": float(len(groups)),
        "train/constant_group_rate": float(constant_groups) / max(len(groups), 1),
        "train/nonzero_advantage_rate": float(nonzero) / max(len(trajectories), 1),
    }


def flatten_steps(
    trajectories: Sequence[ReplayTrajectory],
) -> List[Tuple[RouterStepRecord, float]]:
    return [(step, float(t.advantage)) for t in trajectories for step in t.steps]


def collate_step_batch(
    items: Sequence[Tuple[RouterStepRecord, float]], device: torch.device
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    keys = tuple(items[0][0].features.keys())
    batch = {
        key: torch.cat([step.features[key] for step, _ in items], dim=0).to(device)
        for key in keys
    }
    action_indices = torch.tensor(
        [step.action_idx for step, _ in items], dtype=torch.long, device=device
    )
    old_logprobs = torch.tensor(
        [step.old_logprob for step, _ in items], dtype=torch.float32, device=device
    )
    advantages = torch.tensor(
        [advantage for _, advantage in items], dtype=torch.float32, device=device
    )
    ref_log_probs = torch.cat([step.ref_log_probs for step, _ in items], dim=0).to(device)
    return batch, action_indices, old_logprobs, advantages, ref_log_probs


def update_router(
    model: ViewPolicyModel,
    trajectories: Sequence[ReplayTrajectory],
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    steps = flatten_steps(trajectories)
    if not steps or all(abs(advantage) <= args.advantage_eps for _, advantage in steps):
        return {"update/steps": float(len(steps)), "update/performed": 0.0}

    accum: Dict[str, float] = defaultdict(float)
    count = 0
    model.train()
    for _ in range(max(1, args.update_epochs)):
        random.shuffle(steps)
        for start in range(0, len(steps), max(1, args.update_batch_size)):
            chunk = steps[start : start + max(1, args.update_batch_size)]
            batch, action_indices, old_logprobs, advantages, ref_log_probs = collate_step_batch(
                chunk, device
            )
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
            trainable = [p for p in model.parameters() if p.requires_grad]
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()

            count += len(chunk)
            for key, value in metrics.items():
                accum[key] += float(value) * len(chunk)

    denom = max(count, 1)
    result = {f"update/{key}": value / denom for key, value in accum.items()}
    result["update/steps"] = float(len(steps))
    result["update/performed"] = 1.0
    return result


def rollout_metrics(trajectories: Sequence[ReplayTrajectory]) -> Dict[str, float]:
    if not trajectories:
        return {}
    denom = float(len(trajectories))
    step_records = [step for t in trajectories for step in t.steps]
    metrics = {
        "train/trajectories": denom,
        "train/reward_mean": sum(t.reward for t in trajectories) / denom,
        "train/action_accuracy": sum(
            t.num_correct_steps / max(t.total_steps, 1) for t in trajectories
        )
        / denom,
        "train/episode_success": sum(float(t.won) for t in trajectories) / denom,
        "train/parse_failed_rate": sum(t.parse_failures for t in trajectories)
        / max(len(step_records), 1),
        "train/invalid_ref_rate": sum(t.invalid_refs for t in trajectories)
        / max(len(step_records), 1),
    }
    if step_records:
        metrics["train/rollout_entropy"] = sum(
            step.rollout_entropy for step in step_records
        ) / len(step_records)
        metrics["train/argmax_changed_rate"] = sum(
            float(step.argmax_changed) for step in step_records
        ) / len(step_records)

        indices = torch.tensor([step.action_idx for step in step_records], dtype=torch.long)
        relation, window, outcome, granularity = action_index_to_factors(indices)
        for name, values, classes in (
            ("relation", relation, 4),
            ("window", window, 3),
            ("outcome", outcome, 4),
            ("granularity", granularity, 3),
        ):
            counts = torch.bincount(values, minlength=classes).float()
            shares = (counts / counts.sum().clamp_min(1.0)).tolist()
            for index, share in enumerate(shares):
                if share:
                    metrics[f"train/view_{name}/{index}"] = float(share)
    return metrics


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    iteration: int,
    metrics: Mapping[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "method_name": "MemPrism",
            "view_action_schema_version": VIEW_ACTION_SCHEMA_VERSION,
            "view_action_space_fingerprint": get_action_space_fingerprint(),
            "window_summary_channel": args.window_summary_channel,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "resume_next_iteration": int(iteration) + 1,
            "metrics": dict(metrics),
            "config": vars(args),
        },
        path,
    )


def restore_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    resume_optimizer: bool,
) -> int:
    checkpoint = load_torch(path)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if resume_optimizer and checkpoint.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return int(checkpoint.get("resume_next_iteration", 1))


def write_rollouts(path: Path, trajectories: Sequence[ReplayTrajectory]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for trajectory in trajectories:
            handle.write(
                json.dumps(
                    {
                        "trajectory_id": trajectory.trajectory_id,
                        "group_id": trajectory.group_id,
                        "group_slot": trajectory.group_slot,
                        "split": trajectory.split,
                        "goal": trajectory.goal,
                        "reward": trajectory.reward,
                        "advantage": trajectory.advantage,
                        "num_correct_steps": trajectory.num_correct_steps,
                        "total_steps": trajectory.total_steps,
                        "won": trajectory.won,
                        "steps": trajectory.public_steps,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.router_device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = load_policy_model(args.init_checkpoint, device)
    ref_model = load_policy_model(args.ref_checkpoint, device)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    trainable = set_trainable_parameters(model, args.train_mode)
    optimizer = torch.optim.AdamW(
        [param for _, param in trainable],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = make_grad_scaler(device, args.amp)

    start_iteration = 1
    if args.resume_checkpoint is not None:
        start_iteration = restore_checkpoint(
            args.resume_checkpoint, model, optimizer, not args.no_resume_optimizer
        )

    text_encoder = MiniLMTextEncoder()
    summarizer = EventWindowSummarizer(
        window_size=8, output_dim=128, channel=args.window_summary_channel
    )
    compiler = OpticCompiler()

    records = load_index_parquet(args.index_parquet)
    env = Mind2WebReplayEnv(
        args.mind2web_data, records, history_length=args.history_length
    )

    client = (
        None
        if args.mock
        else VLMModelClient(args.api_base, args.model_name, timeout=args.timeout)
    )
    phi_annotator, phi_uses_model = _build_phi_annotator(args)

    print(
        json.dumps(
            {
                "device": str(device),
                "train_mode": args.train_mode,
                "trainable_tensors": len(trainable),
                "init_checkpoint": str(args.init_checkpoint),
                "ref_checkpoint": str(args.ref_checkpoint),
                "tasks": len(records),
                "tasks_per_iteration": args.tasks_per_iteration,
                "group_size": args.group_size,
                "reward": args.reward,
                "phi_backend": args.phi_backend,
                "phi_uses_model": bool(phi_uses_model),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    metrics_path = args.output_dir / "metrics.jsonl"
    task_indices = list(range(len(records)))

    for iteration in range(start_iteration, args.iterations + 1):
        started = time.time()
        model.eval()
        sampled = random.sample(
            task_indices, k=min(args.tasks_per_iteration, len(task_indices))
        )

        trajectories: List[ReplayTrajectory] = []
        for group_id, episode_index in enumerate(sampled):
            trajectories.extend(
                collect_group(
                    env=env,
                    episode_index=episode_index,
                    group_id=group_id,
                    args=args,
                    model=model,
                    ref_model=ref_model,
                    compiler=compiler,
                    summarizer=summarizer,
                    text_encoder=text_encoder,
                    device=device,
                    client=client,
                    phi_annotator=phi_annotator,
                )
            )

        metrics: Dict[str, float] = {"iteration": float(iteration), "lr": float(args.lr)}
        metrics.update(rollout_metrics(trajectories))
        metrics.update(apply_group_advantages(trajectories, args.advantage_eps))
        metrics.update(update_router(model, trajectories, optimizer, scaler, device, args))
        metrics["elapsed_sec"] = time.time() - started

        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        if args.print_every and iteration % args.print_every == 0:
            print(json.dumps(metrics, ensure_ascii=False), flush=True)

        if args.save_rollouts:
            write_rollouts(
                args.output_dir / f"rollouts_iter_{iteration}.jsonl", trajectories
            )
        if args.save_every and iteration % args.save_every == 0:
            save_checkpoint(
                args.output_dir / f"grpo_iter_{iteration}.pt",
                model,
                optimizer,
                args,
                iteration,
                metrics,
            )

    save_checkpoint(
        args.output_dir / "final.pt", model, optimizer, args, args.iterations, {}
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
