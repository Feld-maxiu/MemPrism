#!/usr/bin/env python3
"""Smoke test for the ALFWORLD environment and MemCompiler view rendering.

This script is intentionally lightweight: it does not load a language model.
It verifies that ALFWORLD data can be found, a TextWorld environment can reset
and step once, the repository action projection works, and a MemCompiler view
can be rendered from the resulting transition.
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import partial
from pathlib import Path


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


def _choose_action(admissible: list[str]) -> str:
    for candidate in ("look", "inventory"):
        if candidate in admissible:
            return candidate
    for candidate in admissible:
        if candidate != "help":
            return candidate
    return admissible[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alfworld-data", default=os.environ.get("ALFWORLD_DATA", "~/.cache/alfworld"))
    parser.add_argument("--split", default="eval_in_distribution", choices=["train", "eval_in_distribution", "eval_out_of_distribution"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--env-num", type=int, default=1)
    parser.add_argument("--group-n", type=int, default=1)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--num-cpus-per-worker", type=float, default=0.1)
    parser.add_argument("--ray-num-cpus", type=int, default=None)
    parser.add_argument("--ray-local-mode", action="store_true")
    parser.add_argument("--skip-env-step", action="store_true")
    parser.add_argument("--view-out", default="artifacts/alfworld_smoke_view.png")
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
        print("Expected layout is usually ~/.cache/alfworld/json_2.1.1 and ~/.cache/alfworld/logic.")
        return 2

    try:
        import ray
        from omegaconf import OmegaConf

        from agent_system.environments.env_manager import AlfWorldEnvironmentManager
        from agent_system.environments.env_package.alfworld import alfworld_projection
        from agent_system.environments.env_package.alfworld.envs import build_alfworld_envs
        from agent_system.event_stream.annotator import EventAnnotator
        from agent_system.event_stream.event_stream import EventStream
        from agent_system.event_stream.events import RawEvent
        from agent_system.view_compiler.compiler import OpticCompiler
        from agent_system.view_compiler.view_types import Granularity, TimeWindow, ViewAction, ViewScope, ViewType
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

        print(f"ALFWORLD_DATA={alfworld_data}")
        print(f"Reset ok: envs={len(infos)}, split={args.split}")
        print(f"Initial observation preview: {obs['anchor'][0][:300].replace(chr(10), ' ')}")
        print(f"Prompt preview: {obs['text'][0][:300].replace(chr(10), ' ')}")
        print(f"Admissible action count: {len(infos[0]['admissible_commands'])}")

        if args.skip_env_step:
            return 0

        actions = [_choose_action(info["admissible_commands"]) for info in infos]
        llm_actions = [f"<think>Smoke test one safe step.</think><action>{action}</action>" for action in actions]
        next_obs, rewards, dones, next_infos = manager.step(llm_actions)

        print(f"Step ok: action={actions[0]!r}, reward={float(rewards[0]):.3f}, done={bool(dones[0])}")
        print(f"Next observation preview: {next_obs['anchor'][0][:300].replace(chr(10), ' ')}")
        print(f"Action valid flag: {bool(next_infos[0]['is_action_valid'])}")

        stream = EventStream(batch_size=len(infos))
        annotator = EventAnnotator()
        for env_idx, action in enumerate(actions):
            raw = RawEvent(
                o_t=obs["anchor"][env_idx],
                a_t=action,
                y_t=next_obs["anchor"][env_idx],
                r_t=float(rewards[env_idx]),
                m_t={"env_idx": env_idx},
            )
            stream.append(raw, annotator(raw), env_idx=env_idx)

        compiler = OpticCompiler()
        view_action = ViewAction(
            view_type=ViewType.TEMPORAL_TRACE,
            scope=ViewScope(TimeWindow.ALL),
            granularity=Granularity.MEDIUM,
        )
        image = compiler.compile(stream, view_action, env_idx=0)
        view_out = Path(args.view_out)
        if not view_out.is_absolute():
            view_out = repo_root / view_out
        view_out.parent.mkdir(parents=True, exist_ok=True)
        image.save(view_out)
        print(f"MemCompiler view rendered: {view_out} ({image.width}x{image.height})")
        return 0
    finally:
        if manager is not None:
            manager.close()
        elif raw_envs is not None:
            raw_envs.close()
        ray.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
