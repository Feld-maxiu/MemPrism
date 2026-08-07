"""Training-only adapters for grouped GRPO on the official ALFRED split.

The benchmark evaluator keeps using :mod:`EBAlfEnv` and greedy view-action
selection.  This module deliberately lives beside that evaluator so official
ALFRED training data and stochastic planner decisions do not change benchmark
behaviour.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F

from embodiedbench.envs.eb_alfred import EBAlfEnv as eb_env_module
from embodiedbench.envs.eb_alfred.EBAlfEnv import EBAlfEnv
from embodiedbench.envs.eb_alfred import utils as alfred_utils

from agent_system.environments.env_package.eb_alfred.planner import (
    MemPrismVLMPlanner,
    _global_stats_tensor,
)
from agent_system.view_compiler.view_types import ViewAction, get_action_by_index


@dataclass(frozen=True)
class OfficialAlfredTask:
    """One language annotation from an official ALFRED split."""

    split: str
    split_index: int
    task: str
    repeat_idx: int
    instruction: str
    trajectory_path: Path

    def to_env_entry(self) -> Dict[str, Any]:
        return {
            "split": self.split,
            "split_index": int(self.split_index),
            "task": self.task,
            "repeat_idx": int(self.repeat_idx),
            "instruction": self.instruction,
            "trajectory_path": str(self.trajectory_path),
        }


class OfficialAlfredTaskDataset:
    """Resolve ``oct21.json`` entries directly to raw ``traj_data.json``."""

    def __init__(
        self,
        data_root: Path,
        split_file: Path,
        split: str = "train",
    ) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        self.split_file = Path(split_file).expanduser().resolve()
        self.split = str(split)
        if not self.split_file.is_file():
            raise FileNotFoundError(f"ALFRED split file not found: {self.split_file}")
        if not self.data_root.is_dir():
            raise FileNotFoundError(f"ALFRED data root not found: {self.data_root}")
        with self.split_file.open("r", encoding="utf-8") as handle:
            split_map = json.load(handle)
        if self.split not in split_map:
            raise KeyError(
                f"Split '{self.split}' is absent from {self.split_file}; "
                f"available={sorted(split_map)}"
            )
        entries = split_map[self.split]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"ALFRED split '{self.split}' is empty or malformed")
        self._entries: List[Dict[str, Any]] = [dict(item) for item in entries]

    def __len__(self) -> int:
        return len(self._entries)

    def trajectory_path(self, entry: Mapping[str, Any]) -> Path:
        return self.data_root / self.split / str(entry["task"]) / "traj_data.json"

    def get(self, index: int) -> OfficialAlfredTask:
        split_index = int(index)
        entry = self._entries[split_index]
        repeat_idx = int(entry["repeat_idx"])
        trajectory_path = self.trajectory_path(entry)
        if not trajectory_path.is_file():
            raise FileNotFoundError(
                f"Missing ALFRED trajectory for split index {split_index}: "
                f"{trajectory_path}"
            )
        with trajectory_path.open("r", encoding="utf-8") as handle:
            trajectory = json.load(handle)
        annotations = trajectory.get("turk_annotations", {}).get("anns", [])
        if repeat_idx < 0 or repeat_idx >= len(annotations):
            raise IndexError(
                f"repeat_idx={repeat_idx} out of range for {trajectory_path}; "
                f"annotations={len(annotations)}"
            )
        instruction = str(annotations[repeat_idx].get("task_desc", "")).strip()
        if not instruction:
            raise ValueError(
                f"Empty task_desc for split index {split_index}, repeat_idx={repeat_idx}"
            )
        return OfficialAlfredTask(
            split=self.split,
            split_index=split_index,
            task=str(entry["task"]),
            repeat_idx=repeat_idx,
            instruction=instruction,
            trajectory_path=trajectory_path,
        )

    def validate(self, max_records: Optional[int] = None) -> Dict[str, Any]:
        count = len(self) if max_records is None else min(len(self), int(max_records))
        task_paths = set()
        task_types: Dict[str, int] = {}
        for index in range(count):
            task = self.get(index)
            task_paths.add(task.task)
            task_type = task.task.split("-", 1)[0]
            task_types[task_type] = task_types.get(task_type, 0) + 1
        return {
            "split": self.split,
            "records": len(self),
            "validated_records": count,
            "unique_trajectories_validated": len(task_paths),
            "task_types_validated": task_types,
            "data_root": str(self.data_root),
            "split_file": str(self.split_file),
        }


class OfficialAlfredTrainEnv(EBAlfEnv):
    """EB-ALFRED environment that restores raw official ALFRED trajectories.

    The parent class remains untouched.  Only its task loading hook is
    overridden; scene restoration, high-level language skills, feedback and
    dense progress computation use the already validated EB implementation.
    """

    def __init__(
        self,
        *,
        data_root: Path,
        task_entry: Mapping[str, Any],
        exp_name: str,
        resolution: int = 500,
        detection_box: bool = False,
    ) -> None:
        self.official_data_root = Path(data_root).expanduser().resolve()
        super().__init__(
            eval_set="base",
            down_sample_ratio=1.0,
            exp_name=exp_name,
            selected_indexes=[],
            detection_box=detection_box,
            resolution=resolution,
        )
        self.set_task_entry(task_entry)

    def set_task_entry(self, task_entry: Mapping[str, Any]) -> None:
        entry = dict(task_entry)
        required = {"split", "task", "repeat_idx"}
        missing = sorted(required.difference(entry))
        if missing:
            raise KeyError(f"Official ALFRED task entry is missing {missing}")
        self.dataset = [entry]
        self.number_of_episodes = 1
        self.selected_indexes = []
        self._current_episode_num = 0
        self._initial_episode_num = 0
        self._reset = False

    def _trajectory_path(self, task: Mapping[str, Any]) -> Path:
        explicit = task.get("trajectory_path")
        if explicit:
            return Path(str(explicit)).expanduser().resolve()
        return (
            self.official_data_root
            / str(task["split"])
            / str(task["task"])
            / "traj_data.json"
        )

    def _reset_controller(self, task: Mapping[str, Any]) -> None:
        trajectory_path = self._trajectory_path(task)
        if not trajectory_path.is_file():
            raise FileNotFoundError(f"ALFRED trajectory not found: {trajectory_path}")
        with trajectory_path.open("r", encoding="utf-8") as handle:
            traj_data = json.load(handle)
        traj_data = copy.deepcopy(traj_data)

        repeat_idx = int(task["repeat_idx"])
        annotations = traj_data.get("turk_annotations", {}).get("anns", [])
        if repeat_idx < 0 or repeat_idx >= len(annotations):
            raise IndexError(
                f"repeat_idx={repeat_idx} out of range for {trajectory_path}"
            )
        instruction = str(
            task.get("instruction") or annotations[repeat_idx].get("task_desc", "")
        ).strip()
        if not instruction:
            raise ValueError(f"Empty instruction for {trajectory_path}")
        annotations[repeat_idx]["task_desc"] = instruction
        self.episode_data = traj_data

        args_dict = {
            "data": str(self.official_data_root),
            "pframe": 300,
            "fast_epoch": False,
            "use_templated_goals": False,
            "dout": "exp/model",
            "pp_folder": "pp",
            "reward_config": self.reward_config_path,
            "max_steps": 1000,
        }
        model_args = alfred_utils.dotdict(args_dict)
        scene = traj_data["scene"]
        scene_name = f"FloorPlan{int(scene['scene_num'])}"
        self.episode_language_instruction = instruction
        self.env.reset(scene_name)
        self.env.restore_scene(
            scene["object_poses"],
            scene["object_toggles"],
            scene["dirty_and_empty"],
        )
        init_action = copy.deepcopy(scene["init_action"])
        if init_action.get("action") == "TeleportFull":
            init_action.pop("rotateOnTeleport", None)
            init_action["standing"] = True
        self.env.step(init_action)
        self.env.set_task(
            traj_data,
            model_args,
            reward_type="dense",
            max_episode_length=self._max_episode_steps,
        )
        self.generate_additional_action_space()
        self._filter_action_space_by_scene()


class SamplingMemPrismVLMPlanner(MemPrismVLMPlanner):
    """Training Router that samples view actions and records policy inputs."""

    def __init__(
        self,
        *args: Any,
        rollout_seed: int,
        view_temperature: float = 1.0,
        **kwargs: Any,
    ) -> None:
        self.rollout_seed = int(rollout_seed)
        self.view_temperature = float(view_temperature)
        if self.view_temperature <= 0:
            raise ValueError("view_temperature must be positive for GRPO sampling")
        self._sampling_generator = torch.Generator(device="cpu")
        self._sampling_generator.manual_seed(self.rollout_seed)
        self.policy_steps: List[Dict[str, Any]] = []
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        super().reset()
        self.policy_steps = []

    def _predict_view_action(self, observation_text: str, goal: str) -> tuple[ViewAction, int]:
        obs_embed = self.text_encoder.encode(observation_text).to(self.planner_device)
        goal_embed = self.text_encoder.encode(goal).to(self.planner_device)
        features = {
            "obs_embed": obs_embed.unsqueeze(0),
            "goal_embed": goal_embed.unsqueeze(0),
            "window_summary": self.summarizer.summarize(
                self.event_stream, env_idx=0
            ).unsqueeze(0),
            "global_stats": _global_stats_tensor(self.event_stream).unsqueeze(0),
        }
        batch = {
            key: value.to(self.planner_device)
            for key, value in features.items()
        }
        with torch.no_grad():
            logits = self.view_policy(batch)
            sample_log_probs = F.log_softmax(
                logits / self.view_temperature,
                dim=-1,
            )
            sample_probs = sample_log_probs.exp()
            action_idx = int(
                torch.multinomial(
                    sample_probs.squeeze(0).cpu(),
                    num_samples=1,
                    generator=self._sampling_generator,
                ).item()
            )
            entropy = float(
                (-(sample_probs * sample_log_probs).sum(dim=-1))[0].item()
            )
            old_logprob = float(sample_log_probs[0, action_idx].item())
            greedy_idx = int(logits.argmax(dim=-1).item())

        self.policy_steps.append({
            "features": {
                key: value.squeeze(0).detach().cpu()
                for key, value in features.items()
            },
            "action_idx": action_idx,
            "old_logprob": old_logprob,
            "rollout_entropy": entropy,
            "greedy_action_idx": greedy_idx,
            "temperature": self.view_temperature,
            "decision_idx": len(self.policy_steps),
        })
        return get_action_by_index(action_idx), action_idx

    def serializable_policy_steps(self) -> List[Dict[str, Any]]:
        return list(self.policy_steps)


def validate_official_alfred_layout(
    data_root: Path,
    split_file: Path,
    split: str = "train",
    max_records: int = 10,
) -> Dict[str, Any]:
    dataset = OfficialAlfredTaskDataset(data_root, split_file, split)
    return dataset.validate(max_records=max_records)


SamplingMemCompilerVLMPlanner = SamplingMemPrismVLMPlanner

__all__: Sequence[str] = (
    "OfficialAlfredTask",
    "OfficialAlfredTaskDataset",
    "OfficialAlfredTrainEnv",
    "SamplingMemPrismVLMPlanner",
    "SamplingMemCompilerVLMPlanner",
    "validate_official_alfred_layout",
)
