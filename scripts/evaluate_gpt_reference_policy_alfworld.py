#!/usr/bin/env python3
"""Evaluate an LLM reference policy on ALFWorld and save trajectories.

This is an environment-level success-rate evaluator for Step A.  It rolls out
an OpenAI-compatible chat model in ALFWorld, records whether each episode was
won, and writes trajectories in the JSONL format accepted by
``generate_memcompiler_distill_data.py``.

Secrets are read from environment variables only:
``OPENAI_API_KEY`` and ``OPENAI_BASE_URL``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np


def _bootstrap_paths() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    local_alfworld_root = repo_root / "agent_system" / "environments" / "env_package" / "alfworld"
    for path in (repo_root, local_alfworld_root):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    return repo_root


REPO_ROOT = _bootstrap_paths()

from scripts.generate_memcompiler_distill_data import OpenAICompatibleChatClient  # noqa: E402


TASKS = [
    "pick_and_place",
    "pick_two_obj_and_place",
    "look_at_obj_in_light",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_clean_then_place_in_recep",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Roll out an LLM reference policy in ALFWorld and report success rate.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--alfworld-data", default=os.environ.get("ALFWORLD_DATA", "~/.cache/alfworld"))
    parser.add_argument("--split", default="eval_in_distribution", choices=["train", "eval_in_distribution", "eval_out_of_distribution"])
    parser.add_argument("--env-num", type=int, default=16)
    parser.add_argument("--group-n", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--run-full-split", action="store_true", help="Run the entire split by sweeping fixed-size environment batches until all games are covered.")
    parser.add_argument("--total-games", type=int, default=0, help="Optional total number of games in the target split. If 0, infer from the ALFWorld dataset directory.")
    parser.add_argument("--start-game-index", type=int, default=0, help="Optional start offset within the split when running a subset or resuming.")
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-cpus-per-worker", type=float, default=0.1)
    parser.add_argument("--ray-num-cpus", type=int, default=None)
    parser.add_argument("--ray-local-mode", action="store_true")

    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.4"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--api-concurrency", type=int, default=32, help="Concurrent chat-completion requests per ALFWorld step.")
    parser.add_argument("--mock", action="store_true", help="Use a cheap deterministic admissible-action policy.")
    parser.add_argument("--skip-api-preflight", action="store_true", help="Skip the tiny API check before starting Ray workers.")
    parser.add_argument("--api-preflight-only", action="store_true", help="Check chat API/model/base-url and exit before starting ALFWorld.")

    parser.add_argument("--trajectory-out", type=Path, default=Path("data/memcompiler/reference_policy_alfworld_trajectories.jsonl"))
    parser.add_argument("--metrics-out", type=Path, default=Path("logs/memcompiler/reference_policy_alfworld_metrics.json"))
    parser.add_argument("--partial-out", type=Path, default=None, help="Checkpoint all trajectory prefixes here. Defaults to trajectory_out + .partial.jsonl.")
    parser.add_argument("--partial-metrics-out", type=Path, default=None, help="Checkpoint partial metrics here. Defaults to metrics_out + .partial.json.")
    parser.add_argument("--progress-save-every-steps", type=int, default=1, help="Save progress every N environment steps. <=0 disables progress checkpoints.")
    parser.add_argument("--save-failed", action="store_true", help="Keep failed trajectories too.")
    parser.add_argument("--save-all", action="store_true", help="Keep every trajectory regardless of success.")
    parser.add_argument("--print-every", type=int, default=1)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "memcompiler-view"))
    parser.add_argument("--wandb-run-name", default=os.environ.get("WANDB_NAME"))
    parser.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", "online"))
    return parser.parse_args()


def _check_alfworld_data(data_dir: Path) -> List[Path]:
    required = [
        data_dir / "json_2.1.1" / "train",
        data_dir / "json_2.1.1" / "valid_seen",
        data_dir / "json_2.1.1" / "valid_unseen",
        data_dir / "logic" / "alfred.pddl",
        data_dir / "logic" / "alfred.twl2",
    ]
    return [path for path in required if not path.exists()]


def split_dir_name(split: str) -> str:
    mapping = {
        "train": "train",
        "eval_in_distribution": "valid_seen",
        "eval_out_of_distribution": "valid_unseen",
    }
    return mapping[split]


def collect_game_files_for_split(data_dir: Path, split: str) -> List[Path]:
    split_dir = data_dir / "json_2.1.1" / split_dir_name(split)
    task_tokens = tuple(TASKS)
    game_files: List[Path] = []
    for path in split_dir.rglob("traj_data.json"):
        root_str = str(path.parent)
        if "movable" in root_str or "Sliced" in root_str:
            continue
        game_file = path.parent / "game.tw-pddl"
        if not game_file.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                traj_data = json.load(f)
            with game_file.open("r", encoding="utf-8") as f:
                game_data = json.load(f)
        except Exception:
            continue
        if traj_data.get("task_type") not in task_tokens:
            continue
        if "solvable" not in game_data or not game_data.get("solvable"):
            continue
        game_files.append(game_file)
    return sorted(game_files)


def build_env_manager(args: argparse.Namespace):
    import ray
    from omegaconf import OmegaConf

    from agent_system.environments.env_manager import AlfWorldEnvironmentManager
    from agent_system.environments.env_package.alfworld import alfworld_projection
    from agent_system.environments.env_package.alfworld.envs import build_alfworld_envs

    if not ray.is_initialized():
        ray_kwargs = {"ignore_reinit_error": True, "local_mode": args.ray_local_mode}
        if args.ray_num_cpus is not None:
            ray_kwargs["num_cpus"] = args.ray_num_cpus
        ray.init(**ray_kwargs)

    config_path = REPO_ROOT / "agent_system" / "environments" / "env_package" / "alfworld" / "configs" / "config_tw.yaml"
    env_kwargs = {"eval_dataset": args.split}
    if getattr(args, "run_full_split", False):
        start_idx = max(0, int(getattr(args, "start_game_index", 0)))
        max_games = max(0, int(args.env_num * args.group_n))
        if max_games > 0:
            env_kwargs["game_files_subset"] = [str(path) for path in collect_game_files_for_split(Path(args.alfworld_data).expanduser().resolve(), args.split)[start_idx:start_idx + max_games]]
    raw_envs = build_alfworld_envs(
        str(config_path),
        seed=args.seed,
        env_num=args.env_num,
        group_n=args.group_n,
        is_train=args.split == "train",
        env_kwargs=env_kwargs,
        resources_per_worker={"num_cpus": args.num_cpus_per_worker, "num_gpus": 0},
    )
    cfg = OmegaConf.create(
        {
            "env": {
                "history_length": args.history_length,
                "env_name": "alfworld/AlfredTWEnv",
                "rollout": {"n": args.group_n},
            }
        }
    )
    return AlfWorldEnvironmentManager(raw_envs, partial(alfworld_projection), cfg)


def build_policy_messages(prompt: str) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a strong ALFWorld reference task policy. "
                "Choose exactly one admissible action from the current prompt. "
                "Your final answer must contain exactly one <action>...</action> tag. "
                "Do not invent actions outside the admissible list. Use English only."
            ),
        },
        {"role": "user", "content": prompt},
    ]


def extract_action_text(model_output: str) -> str:
    match = re.search(r"<action>\s*(.*?)\s*</action>", model_output, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return re.sub(r"\s+", " ", match.group(1)).strip().lower()
    try:
        data = json.loads(model_output)
        action = data.get("action") or data.get("a_t")
        if action:
            return str(action).strip().lower()
    except Exception:
        pass
    return model_output.strip().lower()


def choose_fallback_action(admissible: Sequence[str]) -> str:
    for candidate in ("look", "inventory"):
        if candidate in admissible:
            return candidate
    for candidate in admissible:
        if candidate != "help":
            return candidate
    return admissible[0] if admissible else "look"


def snap_to_admissible(raw_action: str, admissible: Sequence[str]) -> str:
    lowered = {action.lower(): action for action in admissible}
    raw = raw_action.strip().lower()
    if raw in lowered:
        return lowered[raw]
    for action in admissible:
        action_l = action.lower()
        if action_l in raw or raw in action_l:
            return action
    return choose_fallback_action(admissible)


def as_llm_action(action: str) -> str:
    return f"<think>Choose the next admissible ALFWorld action.</think><action>{action}</action>"


class ReferencePolicy:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.client: Optional[OpenAICompatibleChatClient] = None
        if not args.mock:
            api_key = args.api_key if args.api_key is not None else os.environ.get(args.api_key_env, "EMPTY")
            self.client = OpenAICompatibleChatClient(
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                timeout=args.timeout,
                max_retries=args.max_retries,
                retry_sleep=args.retry_sleep,
                json_mode=False,
            )

    def act(self, prompt: str, admissible: Sequence[str]) -> Dict[str, Any]:
        if self.args.mock or self.client is None:
            action = choose_fallback_action(admissible)
            return {
                "model_output": as_llm_action(action),
                "raw_action": action,
                "action": action,
                "snapped": False,
            }
        output = self.client.chat(build_policy_messages(prompt), temperature=self.args.temperature)
        raw_action = extract_action_text(output)
        action = snap_to_admissible(raw_action, admissible)
        return {
            "model_output": output,
            "raw_action": raw_action,
            "action": action,
            "snapped": action.lower() != raw_action.strip().lower(),
        }

    def preflight(self) -> None:
        if self.args.mock or self.client is None:
            return
        self.client.chat(
            [
                {"role": "system", "content": "Return exactly one ALFWorld action tag."},
                {"role": "user", "content": "Admissible actions: look, inventory\nChoose look."},
            ],
            temperature=0.0,
        )


class WandbLogger:
    def __init__(self, args: argparse.Namespace):
        self.run = None
        if not args.wandb:
            return
        import wandb

        self.run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            mode=args.wandb_mode,
            config=vars(args),
        )

    def log(self, metrics: Mapping[str, Any], step: Optional[int] = None) -> None:
        if self.run is not None:
            self.run.log(dict(metrics), step=step)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()


def task_type_from_gamefile(gamefile: str) -> str:
    for task in TASKS:
        if task in gamefile:
            return task
    return "other"


def write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def write_json(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def _chunked(seq: Sequence[Any], size: int) -> Sequence[Sequence[Any]]:
    size = max(1, int(size))
    return [seq[i:i + size] for i in range(0, len(seq), size)]


def default_partial_path(path: Path, suffix: str) -> Path:
    if path.suffix:
        return path.with_name(f"{path.stem}.partial{suffix}")
    return path.with_name(f"{path.name}.partial{suffix}")


def select_saved_trajectories(args: argparse.Namespace, trajectories: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    if args.save_all or args.save_failed:
        return list(trajectories)
    return [trajectory for trajectory in trajectories if trajectory.get("won")]


def summarize(wins: Sequence[float], task_wins: Mapping[str, List[float]], valid_flags: Sequence[float], snapped_flags: Sequence[float]) -> Dict[str, Any]:
    wins_arr = np.asarray(wins, dtype=np.float32)
    metrics: Dict[str, Any] = {
        "episodes": int(len(wins)),
        "success_rate": float(wins_arr.mean()) if len(wins_arr) else 0.0,
        "valid_tag_rate": float(np.mean(valid_flags)) if valid_flags else 0.0,
        "snapped_action_rate": float(np.mean(snapped_flags)) if snapped_flags else 0.0,
    }
    for task, values in task_wins.items():
        if values:
            metrics[f"success_rate/{task}"] = float(np.mean(values))
            metrics[f"episodes/{task}"] = int(len(values))
    return metrics


def main() -> int:
    args = parse_args()
    alfworld_data = Path(args.alfworld_data).expanduser().resolve()
    os.environ["ALFWORLD_DATA"] = str(alfworld_data)
    missing = _check_alfworld_data(alfworld_data)
    if missing:
        print("ALFWORLD_DATA is incomplete or points to the wrong directory:")
        for path in missing:
            print(f"  missing: {path}")
        return 2

    if args.api_key is None and not os.environ.get(args.api_key_env) and "localhost" not in args.base_url and "127.0.0.1" not in args.base_url:
        print(f"Missing API key env var: {args.api_key_env}")
        return 1

    policy = ReferencePolicy(args)
    if not args.skip_api_preflight:
        policy.preflight()
        if args.api_preflight_only:
            print(f"API preflight passed: model={policy.client.model if policy.client else args.model}, base_url={args.base_url}")
            return 0
    elif args.api_preflight_only:
        print("API preflight skipped by --skip-api-preflight.")
        return 0
    logger = WandbLogger(args)
    manager = None
    executor: Optional[ThreadPoolExecutor] = None
    try:
        partial_out = args.partial_out or default_partial_path(args.trajectory_out, ".jsonl")
        partial_metrics_out = args.partial_metrics_out or default_partial_path(args.metrics_out, ".json")
        if not args.mock and args.api_concurrency > 1:
            executor = ThreadPoolExecutor(max_workers=args.api_concurrency, thread_name_prefix="alfworld-api")

        split_game_files = collect_game_files_for_split(alfworld_data, args.split)
        total_games = int(args.total_games) if args.total_games > 0 else len(split_game_files)
        start_game_index = max(0, int(args.start_game_index))
        if start_game_index >= total_games:
            print(f"start_game_index {start_game_index} is out of range for total_games={total_games}")
            return 1
        batch_span = max(1, int(args.env_num * args.group_n))
        if args.run_full_split:
            batch_offsets = list(range(start_game_index, total_games, batch_span))
        else:
            batch_offsets = [start_game_index]

        print(f"ALFWORLD_DATA={alfworld_data}")
        print(f"Evaluating model={args.model}, base_url={args.base_url}, split={args.split}")
        print(f"API concurrency={1 if executor is None else args.api_concurrency}, progress_save_every_steps={args.progress_save_every_steps}")
        print(f"Full split mode={args.run_full_split}, total_games={total_games}, batch_span={batch_span}, batches={len(batch_offsets)}")

        all_trajectories: List[Dict[str, Any]] = []
        all_valid_tag_flags: List[float] = []
        all_snapped_flags: List[float] = []
        all_task_wins: Dict[str, List[float]] = defaultdict(list)
        batch_summaries: List[Dict[str, Any]] = []
        start_time = time.time()

        for batch_idx, batch_start in enumerate(batch_offsets, start=1):
            args.start_game_index = batch_start
            manager = build_env_manager(args)
            obs, infos = manager.reset(kwargs=None)
            env_count = len(infos)
            done = [False] * env_count
            wins = [0.0] * env_count
            valid_tag_flags: List[float] = []
            snapped_flags: List[float] = []
            trajectories: List[Dict[str, Any]] = []
            task_wins: Dict[str, List[float]] = defaultdict(list)

            for env_idx, info in enumerate(infos):
                gamefile = info.get("extra.gamefile", "")
                global_env_idx = batch_start + env_idx
                trajectories.append({
                    "trajectory_id": f"{args.split}_seed{args.seed}_game{global_env_idx}",
                    "goal": manager.tasks[env_idx] if getattr(manager, "tasks", None) else "",
                    "split": args.split,
                    "game_index": global_env_idx,
                    "gamefile": gamefile,
                    "task_type": task_type_from_gamefile(gamefile),
                    "steps": [],
                    "won": False,
                })

            print(f"batch {batch_idx}/{len(batch_offsets)}: start={batch_start}, envs={env_count}")

            for step_idx in range(args.max_steps):
                if all(done):
                    break

                llm_actions: List[str] = []
                step_policy_records: List[Optional[Dict[str, Any]]] = [None] * env_count
                for env_idx in range(env_count):
                    if done[env_idx]:
                        action = "look"
                        policy_record = {"model_output": as_llm_action(action), "raw_action": action, "action": action, "snapped": False}
                        step_policy_records[env_idx] = policy_record

                jobs = [
                    (env_idx, obs["text"][env_idx], infos[env_idx].get("admissible_commands", []))
                    for env_idx in range(env_count)
                    if not done[env_idx]
                ]

                def run_policy(job: Tuple[int, str, Sequence[str]]) -> Tuple[int, Dict[str, Any]]:
                    env_i, prompt, admissible = job
                    return env_i, policy.act(prompt, admissible)

                if executor is None:
                    for job in jobs:
                        env_idx, policy_record = run_policy(job)
                        step_policy_records[env_idx] = policy_record
                else:
                    for env_idx, policy_record in executor.map(run_policy, jobs):
                        step_policy_records[env_idx] = policy_record

                for env_idx, policy_record in enumerate(step_policy_records):
                    if policy_record is None:
                        policy_record = {"model_output": as_llm_action("look"), "raw_action": "look", "action": "look", "snapped": False}
                        step_policy_records[env_idx] = policy_record
                    llm_actions.append(as_llm_action(policy_record["action"]))

                next_obs, rewards, dones_np, infos = manager.step(llm_actions)
                dones_bool = [bool(x) for x in dones_np]

                for env_idx in range(env_count):
                    if done[env_idx]:
                        continue
                    policy_record = step_policy_records[env_idx]
                    valid = bool(infos[env_idx].get("is_action_valid", True))
                    valid_tag_flags.append(float(valid))
                    snapped_flags.append(float(policy_record.get("snapped", False)))
                    trajectories[env_idx]["steps"].append({
                        "observation": obs["anchor"][env_idx],
                        "prompt": obs["text"][env_idx],
                        "action": policy_record["action"],
                        "raw_action": policy_record["raw_action"],
                        "model_output": policy_record["model_output"],
                        "result": next_obs["anchor"][env_idx],
                        "reward": float(rewards[env_idx]),
                        "done": dones_bool[env_idx],
                        "won": bool(infos[env_idx].get("won", False)),
                        "valid_action_tag": valid,
                        "snapped_action": bool(policy_record.get("snapped", False)),
                        "admissible_commands": infos[env_idx].get("admissible_commands", []),
                    })
                    if dones_bool[env_idx]:
                        done[env_idx] = True
                        won = float(bool(infos[env_idx].get("won", False)))
                        wins[env_idx] = won
                        trajectories[env_idx]["won"] = bool(won)
                        trajectories[env_idx]["num_steps"] = len(trajectories[env_idx]["steps"])
                        task_wins[trajectories[env_idx]["task_type"]].append(won)

                metrics = summarize(wins, task_wins, valid_tag_flags, snapped_flags)
                metrics["done_rate"] = float(np.mean(done))
                metrics["step"] = step_idx + 1
                metrics["elapsed_sec"] = time.time() - start_time
                metrics["batch_index"] = batch_idx
                logger.log(metrics, step=len(all_trajectories) + step_idx + 1)
                if args.progress_save_every_steps > 0 and (step_idx + 1) % args.progress_save_every_steps == 0:
                    for env_idx in range(env_count):
                        trajectories[env_idx]["num_steps"] = len(trajectories[env_idx]["steps"])
                        trajectories[env_idx]["finished"] = bool(done[env_idx])
                    progress_metrics = dict(metrics)
                    progress_metrics.update(
                        {
                            "done_count": int(sum(done)),
                            "model": args.model,
                            "base_url": args.base_url,
                            "split": args.split,
                            "env_num": args.env_num,
                            "max_steps": args.max_steps,
                            "task_counts": dict(Counter(t["task_type"] for t in trajectories)),
                            "batch_start_game_index": batch_start,
                        }
                    )
                    saved_so_far = select_saved_trajectories(args, [*all_trajectories, *trajectories])
                    write_jsonl(args.trajectory_out, saved_so_far)
                    write_json(args.metrics_out, progress_metrics)
                    write_jsonl(partial_out, [*all_trajectories, *trajectories])
                    write_json(partial_metrics_out, progress_metrics)
                if (step_idx + 1) % max(1, args.print_every) == 0:
                    cumulative_done = sum(1 for t in [*all_trajectories, *trajectories] if t.get("finished"))
                    cumulative_total = len(all_trajectories) + len(trajectories)
                    print(
                        f"batch {batch_idx}/{len(batch_offsets)} step {step_idx + 1}/{args.max_steps}: "
                        f"done={cumulative_done}/{cumulative_total}, success={metrics['success_rate']:.4f}, "
                        f"valid_tag={metrics['valid_tag_rate']:.4f}, snapped={metrics['snapped_action_rate']:.4f}, "
                        f"saved={len(select_saved_trajectories(args, [*all_trajectories, *trajectories]))}"
                    )
                obs = next_obs

            for env_idx in range(env_count):
                if "num_steps" not in trajectories[env_idx]:
                    trajectories[env_idx]["num_steps"] = len(trajectories[env_idx]["steps"])
                trajectories[env_idx]["finished"] = bool(done[env_idx])

            batch_metrics = summarize(wins, task_wins, valid_tag_flags, snapped_flags)
            batch_metrics.update({
                "done_rate": float(np.mean(done)),
                "elapsed_sec": time.time() - start_time,
                "batch_index": batch_idx,
                "batch_start_game_index": batch_start,
                "episodes": len(trajectories),
            })
            batch_summaries.append(batch_metrics)
            for key, values in task_wins.items():
                all_task_wins[key].extend(values)
            all_valid_tag_flags.extend(valid_tag_flags)
            all_snapped_flags.extend(snapped_flags)
            all_trajectories.extend(trajectories)
            manager.close()
            manager = None

        all_wins = [float(bool(t.get("won", False))) for t in all_trajectories]
        final_metrics = summarize(all_wins, all_task_wins, all_valid_tag_flags, all_snapped_flags)
        final_metrics.update({
            "done_rate": float(np.mean([float(bool(t.get("finished", False))) for t in all_trajectories])) if all_trajectories else 0.0,
            "elapsed_sec": time.time() - start_time,
            "model": args.model,
            "base_url": args.base_url,
            "split": args.split,
            "env_num": args.env_num,
            "max_steps": args.max_steps,
            "dataset_name": args.trajectory_out.stem,
            "run_full_split": bool(args.run_full_split),
            "total_games": total_games,
            "evaluated_games": len(all_trajectories),
            "batch_span": batch_span,
            "num_batches": len(batch_offsets),
            "start_game_index": start_game_index,
            "batch_summaries": batch_summaries,
        })
        final_metrics["task_counts"] = dict(Counter(t["task_type"] for t in all_trajectories))

        saved = select_saved_trajectories(args, all_trajectories)
        write_jsonl(args.trajectory_out, saved)
        write_json(args.metrics_out, final_metrics)
        write_jsonl(partial_out, all_trajectories)
        write_json(partial_metrics_out, final_metrics)
        logger.log({f"final/{key}": value for key, value in final_metrics.items() if isinstance(value, (int, float))})

        print(json.dumps(final_metrics, ensure_ascii=False, indent=2))
        print(f"saved trajectories: {len(saved)} -> {args.trajectory_out}")
        print(f"saved metrics: {args.metrics_out}")
        return 0
    finally:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        logger.finish()
        if manager is not None:
            manager.close()
        try:
            import ray

            ray.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
