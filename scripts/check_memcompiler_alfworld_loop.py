#!/usr/bin/env python3
"""Smoke test MemCompiler's ALFWORLD loop without loading a language model.

This verifies the MemCompiler-facing path:

1. ALFWORLD TextWorld env construction.
2. AlfWorldEnvironmentManager reset/step and action projection.
3. MemCompilerAgent event recording.
4. EventStream annotation and OpticCompiler view rendering.

It intentionally uses a scripted admissible-action policy instead of Qwen/vLLM.
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import partial
from pathlib import Path
from typing import Iterable


def _bootstrap_paths() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    local_alfworld_root = repo_root / "agent_system" / "environments" / "env_package" / "alfworld"
    for path in (repo_root, local_alfworld_root):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    return repo_root


def _check_alfworld_data(data_dir: Path) -> list[Path]:
    required = [
        data_dir / "json_2.1.1" / "train",
        data_dir / "json_2.1.1" / "valid_seen",
        data_dir / "json_2.1.1" / "valid_unseen",
        data_dir / "logic" / "alfred.pddl",
        data_dir / "logic" / "alfred.twl2",
    ]
    return [path for path in required if not path.exists()]


def _choose_action(admissible: Iterable[str]) -> str:
    admissible = list(admissible)
    for candidate in ("look", "inventory"):
        if candidate in admissible:
            return candidate
    for candidate in admissible:
        if candidate != "help":
            return candidate
    return admissible[0] if admissible else "look"


def _as_llm_action(action: str) -> str:
    return f"<think>MemCompiler smoke test chooses an admissible action.</think><action>{action}</action>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alfworld-data", default=os.environ.get("ALFWORLD_DATA", "~/.cache/alfworld"))
    parser.add_argument("--split", default="eval_in_distribution", choices=["train", "eval_in_distribution", "eval_out_of_distribution"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--env-num", type=int, default=1)
    parser.add_argument("--group-n", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--num-cpus-per-worker", type=float, default=0.1)
    parser.add_argument("--ray-num-cpus", type=int, default=None)
    parser.add_argument("--ray-local-mode", action="store_true")
    parser.add_argument("--save-every-step", action="store_true")
    parser.add_argument("--view-dir", default="artifacts/memcompiler_alfworld_smoke")
    return parser.parse_args()


def main() -> int:
    repo_root = _bootstrap_paths()
    args = parse_args()

    alfworld_data = Path(args.alfworld_data).expanduser().resolve()
    os.environ["ALFWORLD_DATA"] = str(alfworld_data)

    missing = _check_alfworld_data(alfworld_data)
    if missing:
        print("ALFWORLD_DATA is incomplete or points to the wrong directory:")
        for path in missing:
            print(f"  missing: {path}")
        return 2

    try:
        import ray
        from omegaconf import OmegaConf

        from agent_system.environments.env_manager import AlfWorldEnvironmentManager
        from agent_system.environments.env_package.alfworld import alfworld_projection
        from agent_system.environments.env_package.alfworld.envs import build_alfworld_envs
        from agent_system.event_stream.annotator import EventAnnotator
        from agent_system.event_stream.event_stream import EventStream
        from agent_system.memcompiler_agent import MemCompilerAgent
        from agent_system.view_compiler.compiler import OpticCompiler
    except Exception as exc:
        print("Failed to import ALFWORLD/MemCompiler dependencies.")
        print(f"{exc.__class__.__name__}: {exc}")
        return 3

    if not ray.is_initialized():
        ray_kwargs = {"ignore_reinit_error": True, "local_mode": args.ray_local_mode}
        if args.ray_num_cpus is not None:
            ray_kwargs["num_cpus"] = args.ray_num_cpus
        ray.init(**ray_kwargs)

    manager = None
    raw_envs = None
    view_dir = Path(args.view_dir)
    if not view_dir.is_absolute():
        view_dir = repo_root / view_dir
    view_dir.mkdir(parents=True, exist_ok=True)

    try:
        config_path = repo_root / "agent_system" / "environments" / "env_package" / "alfworld" / "configs" / "config_tw.yaml"
        raw_envs = build_alfworld_envs(
            str(config_path),
            seed=args.seed,
            env_num=args.env_num,
            group_n=args.group_n,
            is_train=args.split == "train",
            env_kwargs={"eval_dataset": args.split},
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
        manager = AlfWorldEnvironmentManager(raw_envs, partial(alfworld_projection), cfg)
        obs, infos = manager.reset(kwargs=None)

        batch_size = len(infos)
        stream = EventStream(batch_size=batch_size)
        agent = MemCompilerAgent(
            event_stream=stream,
            annotator=EventAnnotator(),
            compiler=OpticCompiler(),
            task_model_fn=None,
        )

        print(f"ALFWORLD_DATA={alfworld_data}")
        print(f"MemCompiler ALFWORLD reset ok: envs={batch_size}, split={args.split}")
        print(f"Initial prompt preview: {obs['text'][0][:240].replace(chr(10), ' ')}")

        dones = [False] * batch_size
        total_rewards = [0.0] * batch_size
        rendered = 0

        for step_idx in range(args.max_steps):
            if all(dones):
                print(f"All environments done at step {step_idx}.")
                break

            actions: list[str] = []
            for env_idx, info in enumerate(infos):
                task_goal = manager.tasks[env_idx] if getattr(manager, "tasks", None) else ""
                _, view_action, view_image = agent.step(
                    observation=obs["anchor"][env_idx],
                    task_goal=task_goal,
                    env_idx=env_idx,
                    metadata={"step": step_idx, "split": args.split},
                )

                if env_idx == 0 and (args.save_every_step or step_idx == 0):
                    view_path = view_dir / f"env{env_idx}_step{step_idx}.png"
                    view_image.save(view_path)
                    rendered += 1

                if dones[env_idx]:
                    action = "look"
                else:
                    action = _choose_action(info.get("admissible_commands", []))
                actions.append(action)

            next_obs, rewards, dones_np, infos = manager.step([_as_llm_action(action) for action in actions])
            dones = [bool(x) for x in dones_np]

            for env_idx, reward in enumerate(rewards):
                reward_value = float(reward)
                total_rewards[env_idx] += reward_value
                agent.record_result(
                    env_action=actions[env_idx],
                    result=next_obs["anchor"][env_idx],
                    reward=reward_value,
                    env_idx=env_idx,
                )

            print(
                "Step "
                f"{step_idx + 1}/{args.max_steps}: "
                f"action={actions[0]!r}, reward={float(rewards[0]):.3f}, "
                f"done={bool(dones[0])}, valid={bool(infos[0].get('is_action_valid', True))}"
            )
            obs = next_obs

        final_view = agent.state[0].last_view_image
        if final_view is not None and not args.save_every_step:
            final_path = view_dir / "env0_final.png"
            final_view.save(final_path)
            rendered += 1

        print(f"MemCompiler stream steps env0: {stream.steps_for(0)}")
        print(f"Total reward env0: {total_rewards[0]:.3f}")
        print(f"Rendered view images: {rendered}, output_dir={view_dir}")
        print("MemCompiler ALFWORLD loop ok.")
        return 0
    finally:
        if manager is not None:
            manager.close()
        elif raw_envs is not None:
            raw_envs.close()
        ray.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
