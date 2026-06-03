#!/usr/bin/env python3
"""Render four V3 MemCompiler preview images from a synthetic ALFWorld trace."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_system.event_stream.annotator import EventAnnotator
from agent_system.event_stream.event_stream import EventStream
from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_compiler.view_types import (
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewScope,
    ViewType,
)
from scripts.test_compiler_on_alfworld import build_alfworld_event_stream


def _preview_task_info() -> Dict[str, Any]:
    return {
        "task_type": "pick_clean_then_place_in_recep",
        "task_desc": "clean mug 1 and place it in cabinet 1",
        "task_id": "alfworld_v3_preview",
        "low_actions": [],
        "high_pddl": [
            {"discrete_action": {"action": "GotoLocation", "args": ["countertop 1"]}},
            {"discrete_action": {"action": "PickupObject", "args": ["mug 1"]}},
            {"discrete_action": {"action": "GotoLocation", "args": ["sinkbasin 1"]}},
            {"discrete_action": {"action": "CleanObject", "args": ["mug 1", "sinkbasin 1"]}},
            {"discrete_action": {"action": "GotoLocation", "args": ["cabinet 1"]}},
            {"discrete_action": {"action": "PutObject", "args": ["mug 1", "cabinet 1"]}},
            {"discrete_action": {"action": "OpenObject", "args": ["cabinet 1"]}},
            {"discrete_action": {"action": "PutObject", "args": ["mug 1", "cabinet 1"]}},
        ],
    }


def _preview_view_actions() -> List[Tuple[str, ViewAction]]:
    return [
        (
            "01_temporal_trace.png",
            ViewAction(
                view_type=ViewType.TEMPORAL_TRACE,
                scope=ViewScope(TimeWindow.ALL, outcome_filter=OutcomeFilter.ALL),
                granularity=Granularity.FINE,
            ),
        ),
        (
            "02_action_effect.png",
            ViewAction(
                view_type=ViewType.ACTION_EFFECT,
                scope=ViewScope(TimeWindow.ALL, outcome_filter=OutcomeFilter.ALL),
                granularity=Granularity.MEDIUM,
            ),
        ),
        (
            "03_entity_state.png",
            ViewAction(
                view_type=ViewType.ENTITY_STATE,
                scope=ViewScope(TimeWindow.ALL, outcome_filter=OutcomeFilter.ALL),
                granularity=Granularity.FINE,
            ),
        ),
        (
            "04_dependency_chain.png",
            ViewAction(
                view_type=ViewType.DEPENDENCY_CHAIN,
                scope=ViewScope(TimeWindow.ALL, outcome_filter=OutcomeFilter.ALL),
                granularity=Granularity.MEDIUM,
            ),
        ),
    ]


def _make_preview_phi() -> Callable[[str], str]:
    """Return a tiny deterministic phi(prompt)->JSON function for ALFWorld-like actions."""

    put_counts = {"mug 1": 0}

    def respond(action: str) -> Dict[str, Any]:
        action = action.strip()

        if action == "GotoLocation countertop 1":
            return {
                "entity": "countertop 1",
                "act_type": "navigate",
                "outcome_type": "state_update",
                "delta_s": [{"key": "agent:location", "new_value": "countertop 1"}],
            }
        if action == "PickupObject mug 1":
            return {
                "entity": "mug 1",
                "act_type": "click",
                "outcome_type": "state_update",
                "delta_s": [{"key": "agent:held_object", "old_value": "none", "new_value": "mug 1"}],
            }
        if action == "GotoLocation sinkbasin 1":
            return {
                "entity": "sinkbasin 1",
                "act_type": "navigate",
                "outcome_type": "state_update",
                "delta_s": [{"key": "agent:location", "old_value": "countertop 1", "new_value": "sinkbasin 1"}],
            }
        if action == "CleanObject mug 1 sinkbasin 1":
            return {
                "entity": "mug 1",
                "act_type": "modify",
                "outcome_type": "state_update",
                "delta_s": [
                    {"key": "mug 1:state", "old_value": "dirty", "new_value": "clean"},
                    {"key": "mug 1:location", "old_value": "countertop 1", "new_value": "sinkbasin 1"},
                ],
            }
        if action == "GotoLocation cabinet 1":
            return {
                "entity": "cabinet 1",
                "act_type": "navigate",
                "outcome_type": "state_update",
                "delta_s": [{"key": "agent:location", "old_value": "sinkbasin 1", "new_value": "cabinet 1"}],
            }
        if action == "PutObject mug 1 cabinet 1":
            put_counts["mug 1"] += 1
            if put_counts["mug 1"] == 1:
                return {
                    "entity": "mug 1",
                    "act_type": "submit",
                    "outcome_type": "exception",
                    "delta_s": [],
                    "tags": ["needs_attention"],
                }
            return {
                "entity": "mug 1",
                "act_type": "submit",
                "outcome_type": "state_update",
                "delta_s": [
                    {"key": "agent:held_object", "old_value": "mug 1", "new_value": "none"},
                    {"key": "mug 1:location", "old_value": "sinkbasin 1", "new_value": "cabinet 1"},
                ],
            }
        if action == "OpenObject cabinet 1":
            return {
                "entity": "cabinet 1",
                "act_type": "modify",
                "outcome_type": "state_update",
                "delta_s": [{"key": "cabinet 1:state", "old_value": "closed", "new_value": "open"}],
            }

        return {
            "entity": "unknown",
            "act_type": "other",
            "outcome_type": "no_observed_change",
            "delta_s": [],
        }

    def model_fn(prompt: str) -> str:
        event_json = prompt.split("EVENT:\n", 1)[1]
        action = json.loads(event_json)["action"]
        return json.dumps(respond(action))

    return model_fn


def build_preview_stream(seed: int = 7) -> Tuple[EventStream, str, List[str]]:
    task_info = _preview_task_info()
    annotator = EventAnnotator(model_fn=_make_preview_phi(), model_first=True, model_input="prompt")
    stream, task_desc, actions, _audit = build_alfworld_event_stream(
        task_info,
        max_steps=16,
        failure_prob=0.0,
        seed=seed,
        annotator=annotator,
        model_driven_phi=True,
        repeat_actions_for_demo=False,
    )
    return stream, task_desc, actions


def render_preview_images(output_dir: Path | str, seed: int = 7) -> List[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    stream, task_desc, actions = build_preview_stream(seed=seed)
    compiler = OpticCompiler()
    current_observation = stream.get_raw(0, stream.steps_for(0) - 1).o_t

    saved_paths: List[Path] = []
    for filename, view_action in _preview_view_actions():
        image = compiler.compile(
            stream,
            view_action,
            env_idx=0,
            observation=current_observation,
            task_goal=task_desc,
        )
        image_path = output_path / filename
        image.save(image_path)
        saved_paths.append(image_path)

    (output_path / "preview_info.json").write_text(
        json.dumps(
            {
                "task_desc": task_desc,
                "actions": actions,
                "images": [path.name for path in saved_paths],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return saved_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Render four ALFWorld-style MemCompiler V3 preview images.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("output_alfworld_v3_preview"),
        help="Directory where the four preview images will be written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Deterministic seed for the synthetic ALFWorld trace.",
    )
    args = parser.parse_args()

    output_paths = render_preview_images(args.output_dir, seed=args.seed)
    print(f"Rendered {len(output_paths)} preview images to {args.output_dir.resolve()}")
    for path in output_paths:
        print(f"  - {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
