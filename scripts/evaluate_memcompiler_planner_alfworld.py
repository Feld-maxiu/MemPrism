#!/usr/bin/env python3
"""Run a trained MemPrism view planner as an ALFWorld agent.

This script evaluates the actual environment success rate instead of single-step
exact match. At each ALFWorld step it:

1. encodes the current observation, task goal, and event-stream summary,
2. uses the trained view planner to select one optical view action,
3. compiles and renders that view from the raw event stream,
4. asks a frozen VLM task policy to choose one admissible environment action,
5. executes the action in ALFWorld and records the result back into the stream.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_ALFWORLD_ROOT = REPO_ROOT / "agent_system" / "environments" / "env_package" / "alfworld"
for path in (REPO_ROOT, LOCAL_ALFWORLD_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from agent_system.event_stream.event_stream import EventStream  # noqa: E402
from agent_system.view_compiler.compiler import OpticCompiler  # noqa: E402
from agent_system.view_compiler.view_types import (  # noqa: E402
    ViewAction,
    get_action_by_index,
    view_action_to_dict,
)
from agent_system.view_planner.encoder import EventWindowSummarizer, MiniLMTextEncoder  # noqa: E402
from scripts.evaluate_gpt_reference_policy_alfworld import (  # noqa: E402
    _check_alfworld_data,
    as_llm_action,
    build_env_manager,
    choose_fallback_action,
    collect_game_files_for_split,
    snap_to_admissible,
    task_type_from_gamefile,
    write_json,
    write_jsonl,
)
from scripts.evaluate_optical_view_vs_text_alfworld import (  # noqa: E402
    VLMModelClient,
    _append_step_to_stream,
    _build_phi_annotator,
    collect_image_metadata,
    encode_image_base64,
    make_command_label,
    parse_prediction,
    validate_model_id,
)
from scripts.generate_memcompiler_distill_data import (  # noqa: E402
    extract_global_stats,
)
from scripts.recent_trace_rendering import (  # noqa: E402
    build_recent_trace_records,
    render_recent_trace_image,
    stack_recent_trace_on_view,
)
from scripts.train_memcompiler_view_planner import ViewPolicyModel, load_torch  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained MemPrism Router in real ALFWorld rollouts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--alfworld-data", default=os.environ.get("ALFWORLD_DATA", "~/.cache/alfworld"))
    parser.add_argument("--split", default="eval_in_distribution", choices=["train", "eval_in_distribution", "eval_out_of_distribution"])
    parser.add_argument("--env-num", type=int, default=16)
    parser.add_argument("--group-n", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--run-full-split", action="store_true")
    parser.add_argument("--total-games", type=int, default=0)
    parser.add_argument("--start-game-index", type=int, default=0)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-cpus-per-worker", type=float, default=0.1)
    parser.add_argument("--ray-num-cpus", type=int, default=None)
    parser.add_argument("--ray-local-mode", action="store_true")

    parser.add_argument(
        "--router-checkpoint",
        "--planner-checkpoint",
        dest="planner_checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument("--d-model", type=int, default=None, help="Override checkpoint d_model if config is absent.")
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--d-feedforward", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--model-name", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--api-concurrency", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--mock", action="store_true", help="Use fallback admissible actions instead of calling the VLM.")

    parser.add_argument("--phi-backend", choices=["none", "qwen", "api", "vllm"], default="vllm")
    parser.add_argument("--qwen-model-path", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--phi-api-base", default="http://localhost:8001/v1")
    parser.add_argument("--phi-model-name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--phi-max-new-tokens", type=int, default=1024)
    parser.add_argument("--phi-timeout", type=int, default=300)

    parser.add_argument("--recent-trace-steps", type=int, default=4)
    parser.add_argument(
        "--window-summary-channel",
        choices=["legacy", "action_frequency"],
        default="legacy",
        help="Window-summary encoder channel. Use legacy for existing ALFWorld checkpoints.",
    )
    parser.add_argument(
        "--task-history-format",
        choices=["verbose", "obs_action"],
        default="verbose",
        help="Format for textual recent history inside the task-policy prompt.",
    )
    parser.add_argument(
        "--vlm-image-max-side",
        type=int,
        default=672,
        help="Maximum long-side resolution for images sent to the VLM. Saved PNGs stay full resolution.",
    )
    parser.add_argument("--disable-recent-trace", action="store_true")
    parser.add_argument("--save-view-dir", type=Path, default=None, help="Optional directory for rendered per-step view PNGs.")
    parser.add_argument("--save-view-every", type=int, default=1)
    parser.add_argument("--trajectory-out", type=Path, default=Path("results/alfworld_memprism_router_trajectories.jsonl"))
    parser.add_argument("--metrics-out", type=Path, default=Path("results/alfworld_memprism_router_metrics.json"))
    parser.add_argument("--partial-out", type=Path, default=None)
    parser.add_argument("--partial-metrics-out", type=Path, default=None)
    parser.add_argument("--progress-save-every-steps", type=int, default=1)
    parser.add_argument("--save-all", action="store_true", help="Save all trajectories, including failed/unfinished ones.")
    parser.add_argument("--print-every", type=int, default=1)
    return parser.parse_args()


def _checkpoint_config(checkpoint: Mapping[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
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
    for arg_key in ("d_model", "obs_dim", "goal_dim", "n_heads", "n_layers", "d_feedforward", "dropout"):
        override = getattr(args, arg_key.replace("-", "_"), None)
        if override is not None:
            config[arg_key] = override
    return config


def load_policy_model(path: Path, device: torch.device, args: argparse.Namespace) -> ViewPolicyModel:
    checkpoint = load_torch(path)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    cfg = _checkpoint_config(checkpoint, args)
    model = ViewPolicyModel(
        d_model=int(cfg["d_model"]),
        obs_dim=int(cfg.get("obs_dim", 384)),
        goal_dim=int(cfg.get("goal_dim", 384)),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        d_feedforward=int(cfg["d_feedforward"]),
        dropout=float(cfg["dropout"]),
    )
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    else:
        if "encoder_state_dict" in checkpoint:
            model.encoder.load_state_dict(checkpoint["encoder_state_dict"], strict=False)
        if "planner_state_dict" in checkpoint:
            model.planner.load_state_dict(checkpoint["planner_state_dict"], strict=False)
    model.to(device)
    model.eval()
    return model


def _global_stats_tensor(stream: EventStream) -> torch.Tensor:
    from agent_system.view_planner.encoder import GLOBAL_STATS_KEYS

    stats = extract_global_stats(stream)
    return torch.tensor([float(stats.get(key, 0.0)) for key in GLOBAL_STATS_KEYS], dtype=torch.float32)


def predict_view_action(
    model: ViewPolicyModel,
    stream: EventStream,
    observation: str,
    goal: str,
    summarizer: EventWindowSummarizer,
    text_encoder: MiniLMTextEncoder,
    device: torch.device,
) -> Tuple[ViewAction, int]:
    obs_embed = text_encoder.encode(observation).to(device)
    goal_embed = text_encoder.encode(goal).to(device)
    features = {
        "obs_embed": obs_embed.unsqueeze(0),
        "goal_embed": goal_embed.unsqueeze(0),
        "window_summary": summarizer.summarize(stream, env_idx=0).unsqueeze(0),
        "global_stats": _global_stats_tensor(stream).unsqueeze(0),
    }
    batch = {key: value.to(device) for key, value in features.items()}
    with torch.no_grad():
        logits = model(batch)
        action_idx = int(logits.argmax(dim=-1).item())
    return get_action_by_index(action_idx), action_idx


def render_planner_view(
    compiler: OpticCompiler,
    stream: EventStream,
    view_action: ViewAction,
    history_steps: Sequence[Dict[str, Any]],
    observation: str,
    goal: str,
    recent_trace_steps: int,
) -> Tuple[Any, Dict[str, Any]]:
    image = compiler.compile(
        stream=stream,
        view_action=view_action,
        env_idx=0,
        observation=observation,
        task_goal=goal,
    )
    original_size = image.size
    original_info = dict(image.info)
    trace_size = None

    meta = collect_image_metadata(
        image,
        source="planner_view",
        view_type=view_action.view_type.name.lower(),
        original_size=original_size,
        trace_size=trace_size,
    )
    for key in ("state_table_band_count", "state_table_max_width", "state_table_steps_per_band"):
        if key in original_info and key not in meta:
            meta[key] = original_info[key]
    meta["view_action"] = view_action_to_dict(view_action)
    meta["original_view_action"] = view_action_to_dict(view_action)
    meta["recent_trace_steps"] = recent_trace_steps
    return image, meta


def policy_admissible_actions(admissible: Sequence[str]) -> List[str]:
    """Remove meta/help commands that pollute ALFWorld rollout history."""
    commands = [str(cmd) for cmd in admissible]
    filtered = [cmd for cmd in commands if cmd.strip().lower() != "help"]
    return filtered or commands


def build_view_prompt(
    goal: str,
    observation: str,
    admissible: Sequence[str],
    recent_trace_steps: int,
    history_steps: Optional[Sequence[Dict[str, Any]]] = None,
    task_history_format: str = "verbose",
) -> str:
    step_count = len(history_steps) if history_steps else 0
    current_step = step_count + 1
    admissible_actions = ", ".join(str(cmd) for cmd in admissible)

    recent_records = build_recent_trace_records(
        history_steps or [],
        current_step=len(history_steps) if history_steps else 0,
        step_count=recent_trace_steps,
        observation_keys=("observation", "o_t"),
        action_keys=("action", "raw_action", "a_t", "reference_next_action"),
        result_keys=("result", "y_t"),
        field_labels=("observation", "action", "result"),
        observation_limit=2048,
        action_limit=512,
        result_limit=1024,
    )
    history_blocks: List[str] = []
    total_recent = len(recent_records)
    for idx, record in enumerate(recent_records):
        distance = total_recent - idx
        if distance <= 1:
            label = "Previous Step"
        elif distance == 2:
            label = "Two Steps Ago"
        else:
            label = f"{distance} Steps Ago"
        field_lines = [label]
        for field_name, field_value in record.get("fields", []):
            field_lines.append(f"{field_name}: {field_value}")
        history_blocks.append("\n".join(field_lines))
    recent_history_text = "\n\n".join(history_blocks) if history_blocks else "(none)"
    if task_history_format == "obs_action":
        action_history_blocks: List[str] = []
        first_step_number = current_step - total_recent
        for idx, record in enumerate(recent_records):
            fields = {str(name): value for name, value in record.get("fields", [])}
            action_history_blocks.append(
                "\n".join(
                    [
                        f"Step {first_step_number + idx}:",
                        f"observation: {fields.get('observation', '')}",
                        f"action: {fields.get('action', '')}",
                    ]
                )
            )
        action_history = "\n\n".join(action_history_blocks) if action_history_blocks else "(none)"
        history_section = (
            f"Prior to this step, you have already taken {step_count} step(s). Below are the\n"
            f"most recent 4 observations and the corresponding actions you took: {action_history}.\n"
            f"You are now at step {current_step} and your current observation is: {observation}"
        )
    else:
        history_section = f"""Prior to this step, you have already taken {step_count} step(s).

Recent interaction history:
{recent_history_text}

You are now at step {current_step} and your current observation is: {observation}"""

    prompt = f"""<image>
You are an expert agent operating in the ALFRED embodied Environment.
Your task is to: {goal}
{history_section}
Your admissible actions of the current situation are: [{admissible_actions}].

The image provides an optical view relevant to this task.

Now it's your turn to take an action.
You should first reason step-by-step about the current situation.
This reasoning process MUST be enclosed within <think></think> tags.
Once you've finished your reasoning, you should choose an admissible action
for the current step and present it within <action></action> tags."""
    return prompt


def save_view_image(
    save_dir: Optional[Path],
    env_idx: int,
    step_idx: int,
    image: Any,
    save_every: int,
) -> str:
    if save_dir is None or save_every <= 0 or step_idx % save_every != 0:
        return ""
    env_dir = save_dir / f"env_{env_idx:03d}"
    env_dir.mkdir(parents=True, exist_ok=True)
    path = env_dir / f"step_{step_idx:03d}.png"
    image.save(path)
    return str(path)


def summarize_metrics(
    trajectories: Sequence[Mapping[str, Any]],
    done: Sequence[bool],
    valid_flags: Sequence[float],
    snapped_flags: Sequence[float],
    parse_failed_flags: Sequence[float],
    task_wins: Mapping[str, List[float]],
    view_action_counts: Counter,
    args: argparse.Namespace,
    elapsed: float,
) -> Dict[str, Any]:
    wins = [float(bool(t.get("won", False))) for t in trajectories]
    step_records = [step for traj in trajectories for step in traj.get("steps", [])]
    prompt_tokens_per_step = [
        float(step["policy_prompt_tokens"])
        for step in step_records
        if step.get("policy_prompt_tokens") is not None
    ]
    prompt_token_calls = [
        float(step["policy_prompt_token_calls"])
        for step in step_records
        if step.get("policy_prompt_token_calls") is not None
    ]
    metrics: Dict[str, Any] = {
        "episodes": len(trajectories),
        "success_rate": float(np.mean(wins)) if wins else 0.0,
        "done_rate": float(np.mean(done)) if done else 0.0,
        "valid_action_rate": float(np.mean(valid_flags)) if valid_flags else 0.0,
        "snapped_action_rate": float(np.mean(snapped_flags)) if snapped_flags else 0.0,
        "parse_failed_rate": float(np.mean(parse_failed_flags)) if parse_failed_flags else 0.0,
        "elapsed_sec": elapsed,
        "split": args.split,
        "env_num": args.env_num,
        "max_steps": args.max_steps,
        "planner_checkpoint": str(args.planner_checkpoint),
        "model": args.model_name,
        "api_base": args.api_base,
        "phi_backend": args.phi_backend,
        "recent_trace_steps": args.recent_trace_steps,
        "view_action_distribution": dict(view_action_counts.most_common()),
        "policy_prompt_tokens_total": float(np.sum(prompt_tokens_per_step)) if prompt_tokens_per_step else 0.0,
        "policy_prompt_tokens_step_count": int(len(prompt_tokens_per_step)),
        "policy_prompt_tokens_per_step_mean": float(np.mean(prompt_tokens_per_step)) if prompt_tokens_per_step else 0.0,
        "policy_prompt_tokens_per_call_mean": (
            float(np.sum(prompt_tokens_per_step) / max(np.sum(prompt_token_calls), 1.0))
            if prompt_tokens_per_step and prompt_token_calls
            else 0.0
        ),
    }
    for task, values in task_wins.items():
        if values:
            metrics[f"success_rate/{task}"] = float(np.mean(values))
            metrics[f"episodes/{task}"] = int(len(values))
    return metrics


def response_usage_int(result: Mapping[str, Any], key: str) -> Optional[int]:
    usage = result.get("usage") if isinstance(result, Mapping) else None
    if not isinstance(usage, Mapping):
        return None
    value = usage.get(key)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def select_saved_trajectories(args: argparse.Namespace, trajectories: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    if args.save_all:
        return list(trajectories)
    return [trajectory for trajectory in trajectories if trajectory.get("won")]


def main() -> int:
    args = parse_args()
    if args.disable_recent_trace:
        args.recent_trace_steps = 0
    args.recent_trace_steps = max(0, int(args.recent_trace_steps))

    alfworld_data = Path(args.alfworld_data).expanduser().resolve()
    os.environ["ALFWORLD_DATA"] = str(alfworld_data)
    missing = _check_alfworld_data(alfworld_data)
    if missing:
        print("ALFWORLD_DATA is incomplete or points to the wrong directory:")
        for path in missing:
            print(f"  missing: {path}")
        return 2

    if args.phi_backend in {"api", "vllm"}:
        if not args.phi_api_base:
            args.phi_api_base = args.api_base
        if not args.phi_model_name:
            args.phi_model_name = args.qwen_model_path

    client: Optional[VLMModelClient] = None
    if not args.mock:
        client = VLMModelClient(api_base=args.api_base, model_name=args.model_name, timeout=args.timeout)
        validate_model_id(client, "main")
        args.model_name = client.model_name
        if args.phi_backend in {"api", "vllm"}:
            phi_client = VLMModelClient(api_base=args.phi_api_base, model_name=args.phi_model_name, timeout=args.phi_timeout)
            validate_model_id(phi_client, "phi")
            args.phi_model_name = phi_client.model_name

    phi_annotator, phi_enabled = _build_phi_annotator(args)
    device = torch.device(args.device)
    model = load_policy_model(args.planner_checkpoint, device, args)
    compiler = OpticCompiler()
    summarizer = EventWindowSummarizer(window_size=8, output_dim=128, channel=args.window_summary_channel)
    text_encoder = MiniLMTextEncoder()

    print(f"ALFWORLD_DATA={alfworld_data}")
    print(f"Planner checkpoint={args.planner_checkpoint}")
    print(f"Task model={args.model_name} @ {args.api_base}")
    print(f"Phi backend={args.phi_backend}")
    if args.phi_backend in {"api", "vllm"}:
        print(f"Phi model={args.phi_model_name} @ {args.phi_api_base}")
    print(f"RecentTrace steps={args.recent_trace_steps}")
    print(f"VLM image max side={args.vlm_image_max_side}")

    manager = None
    executor: Optional[ThreadPoolExecutor] = None
    try:
        if not args.mock and args.api_concurrency > 1:
            executor = ThreadPoolExecutor(max_workers=args.api_concurrency, thread_name_prefix="memcompiler-api")
        split_game_files = collect_game_files_for_split(alfworld_data, args.split)
        total_games = int(args.total_games) if args.total_games > 0 else len(split_game_files)
        start_game_index = max(0, int(args.start_game_index))
        batch_span = max(1, int(args.env_num * args.group_n))
        batch_offsets = list(range(start_game_index, total_games, batch_span)) if args.run_full_split else [start_game_index]

        task_wins: Dict[str, List[float]] = defaultdict(list)
        valid_flags: List[float] = []
        snapped_flags: List[float] = []
        parse_failed_flags: List[float] = []
        view_action_counts: Counter = Counter()
        trajectories: List[Dict[str, Any]] = []

        partial_out = args.partial_out or args.trajectory_out.with_name(f"{args.trajectory_out.stem}.partial.jsonl")
        partial_metrics_out = args.partial_metrics_out or args.metrics_out.with_name(f"{args.metrics_out.stem}.partial.json")
        start_time = time.time()

        for batch_idx, batch_start in enumerate(batch_offsets, start=1):
            args.start_game_index = batch_start
            manager = build_env_manager(args)
            obs, infos = manager.reset(kwargs=None)
            env_count = len(infos)

            streams = [EventStream(batch_size=1) for _ in range(env_count)]
            done = [False] * env_count
            batch_trajectories: List[Dict[str, Any]] = []

            for env_idx, info in enumerate(infos):
                gamefile = info.get("extra.gamefile", "")
                global_env_idx = batch_start + env_idx
                batch_trajectories.append({
                    "trajectory_id": f"{args.split}_seed{args.seed}_game{global_env_idx}",
                    "goal": manager.tasks[env_idx] if getattr(manager, "tasks", None) else "",
                    "split": args.split,
                    "game_index": global_env_idx,
                    "gamefile": gamefile,
                    "task_type": task_type_from_gamefile(gamefile),
                    "steps": [],
                    "won": False,
                })

            for step_idx in range(args.max_steps):
                if all(done):
                    break

                step_records: List[Optional[Dict[str, Any]]] = [None] * env_count
                jobs: List[Tuple[int, str, List[str], str, Any, Dict[str, Any], str]] = []

                for env_idx in range(env_count):
                    if done[env_idx]:
                        continue
                    goal = batch_trajectories[env_idx]["goal"]
                    current_observation = obs["anchor"][env_idx]
                    raw_admissible = infos[env_idx].get("admissible_commands", [])
                    admissible = policy_admissible_actions(raw_admissible)
                    if not batch_trajectories[env_idx].get("task_entities"):
                        task_entities = []
                        if phi_enabled and phi_annotator is not None and hasattr(phi_annotator, "extract_task_entities"):
                            task_entities = phi_annotator.extract_task_entities(goal)
                        batch_trajectories[env_idx]["task_entities"] = task_entities
                    view_action, view_action_idx = predict_view_action(
                        model,
                        streams[env_idx],
                        current_observation,
                        goal,
                        summarizer,
                        text_encoder,
                        device,
                    )
                    view_action_counts[f"{view_action_idx}:{view_action.view_type.name}/{view_action.scope.time_window.name}/{view_action.scope.outcome_filter.name}/{view_action.granularity.name}"] += 1
                    image, image_meta = render_planner_view(
                        compiler,
                        streams[env_idx],
                        view_action,
                        batch_trajectories[env_idx]["steps"],
                        current_observation,
                        goal,
                        args.recent_trace_steps,
                    )
                    image_path = save_view_image(args.save_view_dir, batch_start + env_idx, step_idx, image, args.save_view_every)
                    image_meta["path"] = image_path
                    prompt = build_view_prompt(
                        goal,
                        current_observation,
                        admissible,
                        args.recent_trace_steps,
                        batch_trajectories[env_idx]["steps"],
                        task_history_format=args.task_history_format,
                    )
                    jobs.append((env_idx, prompt, admissible, current_observation, image, image_meta, goal))

                def run_policy(job: Tuple[int, str, List[str], str, Any, Dict[str, Any], str]) -> Tuple[int, Dict[str, Any]]:
                    env_idx, prompt, admissible, current_observation, image, image_meta, goal = job
                    if args.mock or client is None:
                        action = choose_fallback_action(admissible)
                        return env_idx, {
                            "model_output": as_llm_action(action),
                            "raw_action": action,
                            "action": action,
                            "snapped": False,
                            "parse_failed": False,
                            "prompt": prompt,
                            "policy_admissible_commands": list(admissible),
                            "view_image_metadata": image_meta,
                        }
                    image_b64 = encode_image_base64(image, max_side=args.vlm_image_max_side)
                    content = [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                    ]
                    result = client.chat(
                        [{"role": "user", "content": content}],
                        temperature=args.temperature,
                        max_tokens=args.max_new_tokens,
                    )
                    prompt_tokens = response_usage_int(result, "prompt_tokens")
                    choices = result.get("choices", [])
                    response = choices[0].get("message", {}).get("content", "") if choices else ""
                    parsed = parse_prediction(response)
                    parse_failed = parsed is None
                    raw_action = parsed.get("action") if parsed else choose_fallback_action(admissible)
                    action = snap_to_admissible(raw_action, admissible)
                    snapped = action.lower() != str(raw_action).strip().lower()

                    MAX_RETRIES = 2
                    retry_count = 0
                    while snapped and retry_count < MAX_RETRIES and not parse_failed:
                        retry_count += 1
                        admissible_list = ", ".join(admissible)
                        retry_message = (
                            f"Your previous action '{raw_action}' is not in the admissible actions list.\n"
                            f"The admissible actions are: [{admissible_list}].\n"
                            f"Please choose exactly one action from this list and output it within <action></action> tags."
                        )
                        retry_result = client.chat(
                            [
                                {"role": "user", "content": content},
                                {"role": "assistant", "content": response},
                                {"role": "user", "content": retry_message},
                            ],
                            temperature=args.temperature,
                            max_tokens=args.max_new_tokens,
                        )
                        retry_choices = retry_result.get("choices", [])
                        retry_response = retry_choices[0].get("message", {}).get("content", "") if retry_choices else ""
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

                    return env_idx, {
                        "model_output": response,
                        "raw_action": raw_action,
                        "action": action,
                        "snapped": snapped,
                        "parse_failed": parse_failed,
                        "prompt": prompt,
                        "policy_admissible_commands": list(admissible),
                        "view_image_metadata": image_meta,
                        "policy_prompt_tokens": int(prompt_tokens) if prompt_tokens is not None else None,
                        "policy_prompt_token_calls": 1 if prompt_tokens is not None else None,
                    }

                if executor is None:
                    for job in jobs:
                        env_idx, policy_record = run_policy(job)
                        step_records[env_idx] = policy_record
                else:
                    for env_idx, policy_record in executor.map(run_policy, jobs):
                        step_records[env_idx] = policy_record

                llm_actions: List[str] = []
                for env_idx in range(env_count):
                    if done[env_idx]:
                        llm_actions.append(as_llm_action("look"))
                        continue
                    record = step_records[env_idx]
                    if record is None:
                        action = choose_fallback_action(policy_admissible_actions(infos[env_idx].get("admissible_commands", [])))
                        record = {
                            "model_output": as_llm_action(action),
                            "raw_action": action,
                            "action": action,
                            "snapped": False,
                            "parse_failed": True,
                            "prompt": "",
                            "policy_admissible_commands": policy_admissible_actions(infos[env_idx].get("admissible_commands", [])),
                            "view_image_metadata": {},
                            "policy_prompt_tokens": None,
                            "policy_prompt_token_calls": None,
                        }
                        step_records[env_idx] = record
                    llm_actions.append(as_llm_action(record["action"]))

                next_obs, rewards, dones_np, infos = manager.step(llm_actions)
                dones_bool = [bool(x) for x in dones_np]

                for env_idx in range(env_count):
                    if done[env_idx]:
                        continue
                    record = step_records[env_idx] or {}
                    valid = bool(infos[env_idx].get("is_action_valid", True))
                    won = bool(infos[env_idx].get("won", False))
                    step_payload = {
                        "observation": obs["anchor"][env_idx],
                        "task_goal": goal,
                        "task_entities": list(batch_trajectories[env_idx].get("task_entities") or []),
                        "prompt": record.get("prompt", ""),
                        "action": record.get("action", ""),
                        "raw_action": record.get("raw_action", ""),
                        "model_output": record.get("model_output", ""),
                        "result": next_obs["anchor"][env_idx],
                        "reward": float(rewards[env_idx]),
                        "done": dones_bool[env_idx],
                        "won": won,
                        "valid_action_tag": not bool(record.get("parse_failed", False)),
                        "is_action_valid": valid,
                        "snapped_action": bool(record.get("snapped", False)),
                        "parse_failed": bool(record.get("parse_failed", False)),
                        "admissible_commands": infos[env_idx].get("admissible_commands", []),
                        "policy_admissible_commands": record.get("policy_admissible_commands", []),
                        "view_image_metadata": record.get("view_image_metadata", {}),
                        "policy_prompt_tokens": record.get("policy_prompt_tokens"),
                        "policy_prompt_token_calls": record.get("policy_prompt_token_calls"),
                    }
                    batch_trajectories[env_idx]["steps"].append(step_payload)
                    _append_step_to_stream(
                        streams[env_idx],
                        step_payload,
                        len(batch_trajectories[env_idx]["steps"]) - 1,
                        annotator=phi_annotator if phi_enabled else None,
                    )
                    valid_flags.append(float(valid))
                    snapped_flags.append(float(record.get("snapped", False)))
                    parse_failed_flags.append(float(record.get("parse_failed", False)))

                    if dones_bool[env_idx]:
                        done[env_idx] = True
                        batch_trajectories[env_idx]["won"] = won
                        batch_trajectories[env_idx]["num_steps"] = len(batch_trajectories[env_idx]["steps"])
                        batch_trajectories[env_idx]["finished"] = True
                        task_wins[batch_trajectories[env_idx]["task_type"]].append(float(won))

                elapsed = time.time() - start_time
                metrics = summarize_metrics(
                    [*trajectories, *batch_trajectories],
                    done,
                    valid_flags,
                    snapped_flags,
                    parse_failed_flags,
                    task_wins,
                    view_action_counts,
                    args,
                    elapsed,
                )
                metrics["step"] = step_idx + 1
                metrics["batch_index"] = batch_idx
                if args.progress_save_every_steps > 0 and (step_idx + 1) % args.progress_save_every_steps == 0:
                    for env_idx in range(env_count):
                        batch_trajectories[env_idx]["num_steps"] = len(batch_trajectories[env_idx]["steps"])
                        batch_trajectories[env_idx]["finished"] = bool(done[env_idx])
                    write_jsonl(args.trajectory_out, select_saved_trajectories(args, [*trajectories, *batch_trajectories]))
                    write_json(args.metrics_out, metrics)
                    write_jsonl(partial_out, [*trajectories, *batch_trajectories])
                    write_json(partial_metrics_out, metrics)
                if (step_idx + 1) % max(1, args.print_every) == 0:
                    cumulative_done = sum(1 for t in [*trajectories, *batch_trajectories] if t.get("finished"))
                    cumulative_total = len(trajectories) + len(batch_trajectories)
                    print(
                        f"batch {batch_idx}/{len(batch_offsets)} step {step_idx + 1}/{args.max_steps}: "
                        f"done={cumulative_done}/{cumulative_total}, success={metrics['success_rate']:.4f}, "
                        f"valid={metrics['valid_action_rate']:.4f}, parse_fail={metrics['parse_failed_rate']:.4f}, "
                        f"saved={len(select_saved_trajectories(args, [*trajectories, *batch_trajectories]))}"
                    )
                obs = next_obs

            for env_idx in range(env_count):
                batch_trajectories[env_idx]["num_steps"] = len(batch_trajectories[env_idx]["steps"])
                batch_trajectories[env_idx]["finished"] = bool(done[env_idx])

            trajectories.extend(batch_trajectories)
            manager.close()
            manager = None

        final_metrics = summarize_metrics(
            trajectories,
            [bool(t.get("finished", False)) for t in trajectories],
            valid_flags,
            snapped_flags,
            parse_failed_flags,
            task_wins,
            view_action_counts,
            args,
            time.time() - start_time,
        )
        final_metrics["task_counts"] = dict(Counter(t["task_type"] for t in trajectories))
        final_metrics["run_full_split"] = bool(args.run_full_split)
        final_metrics["total_games"] = total_games
        final_metrics["evaluated_games"] = len(trajectories)
        final_metrics["batch_span"] = batch_span
        final_metrics["num_batches"] = len(batch_offsets)
        write_jsonl(args.trajectory_out, select_saved_trajectories(args, trajectories))
        write_json(args.metrics_out, final_metrics)
        write_jsonl(partial_out, trajectories)
        write_json(partial_metrics_out, final_metrics)
        print(json.dumps(final_metrics, ensure_ascii=False, indent=2))
        print(f"saved trajectories: {args.trajectory_out}")
        print(f"saved metrics: {args.metrics_out}")
        return 0
    finally:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        if manager is not None:
            manager.close()
        try:
            import ray

            ray.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
