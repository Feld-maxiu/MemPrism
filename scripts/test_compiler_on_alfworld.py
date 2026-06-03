#!/usr/bin/env python3
"""
MemCompiler 光学视图编译器测试脚本 - 在 ALFWorld 数据集上生成视图图片。

用法:
    python scripts/test_compiler_on_alfworld.py \
        --data_dir /home/Administrator/.cache/alfworld \
        --output_dir ./output_views \
        --num_tasks 3 \
        --max_steps 24

从 ALFWorld traj_data.json 轨迹数据构建事件流，并用所有视图类型编译光学视图。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_system.event_stream.events import (
    OutcomeType,
    RawEvent,
    StateDiff,
    StructuredEvent,
)
from agent_system.event_stream.event_stream import EventStream
from agent_system.event_stream.annotator import EventAnnotator
from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_compiler.view_types import (
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewScope,
    ViewType,
)


# ===========================================================================
# ALFWorld 数据加载
# ===========================================================================

ALFWORLD_TASK_TYPES = [
    "pick_and_place_simple", "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep",
    "look_at_obj_in_light", "pick_two_obj_and_place",
]

# 每类任务的典型对象
TASK_OBJECTS = {
    "pick_and_place_simple": ("mug", "countertop"),
    "pick_clean_then_place_in_recep": ("apple", "sinkbasin", "fridge"),
    "pick_heat_then_place_in_recep": ("potato", "microwave", "countertop"),
    "pick_cool_then_place_in_recep": ("tomato", "fridge", "countertop"),
    "look_at_obj_in_light": ("alarmclock", "desklamp"),
    "pick_two_obj_and_place": ("soapbottle", "spraybottle", "cabinet"),
}

# 可导航的位置
LOCATIONS = [
    "countertop 1", "cabinet 1", "fridge 1", "sinkbasin 1",
    "microwave 1", "desk 1", "diningtable 1", "shelf 1",
]

DEFAULT_TASK_PATTERNS = {
    "pick_and_place_simple": [
        "goto[1] cabinet 1",
        "open[1] cabinet 1",
        "look[1] inside cabinet 1",
        "pick[1] mug 1 from cabinet 1",
        "close[1] cabinet 1",
        "goto[1] countertop 1",
        "put[1] mug 1 in/on countertop 1",
    ],
    "pick_clean_then_place_in_recep": [
        "goto[1] sinkbasin 1",
        "open[1] sinkbasin 1",
        "pick[1] apple 1 from countertop 1",
        "clean[1] apple 1 with sinkbasin 1",
        "goto[1] fridge 1",
        "open[1] fridge 1",
        "put[1] apple 1 in fridge 1",
        "close[1] fridge 1",
    ],
    "pick_heat_then_place_in_recep": [
        "goto[1] microwave 1",
        "open[1] microwave 1",
        "pick[1] potato 1 from countertop 1",
        "heat[1] potato 1 with microwave 1",
        "close[1] microwave 1",
        "goto[1] countertop 1",
        "put[1] potato 1 in/on countertop 1",
    ],
    "pick_cool_then_place_in_recep": [
        "goto[1] fridge 1",
        "open[1] fridge 1",
        "pick[1] tomato 1 from countertop 1",
        "cool[1] tomato 1 with fridge 1",
        "close[1] fridge 1",
        "goto[1] countertop 1",
        "put[1] tomato 1 in/on countertop 1",
    ],
    "look_at_obj_in_light": [
        "goto[1] desk 1",
        "toggle[1] desklamp 1 on",
        "look[1] at alarmclock 1",
        "look[1] at bookshelf 1",
        "toggle[1] desklamp 1 off",
    ],
    "pick_two_obj_and_place": [
        "goto[1] cabinet 1",
        "open[1] cabinet 1",
        "pick[1] soapbottle 1 from cabinet 1",
        "pick[1] spraybottle 1 from cabinet 1",
        "close[1] cabinet 1",
        "goto[1] diningtable 1",
        "put[1] soapbottle 1 on diningtable 1",
        "put[1] spraybottle 1 on diningtable 1",
    ],
}

@dataclass
class ActionSelection:
    """Auditable action trace chosen from high_pddl, low_actions, or fallback."""

    actions: List[str]
    source: str
    warnings: List[str] = field(default_factory=list)
    repeated: bool = False


def find_traj_files(data_dir: str, limit: int = 10) -> List[str]:
    """递归查找 data_dir 下的所有 traj_data.json 文件。"""
    traj_files = []
    for root, dirs, files in os.walk(data_dir):
        if "traj_data.json" in files:
            traj_files.append(os.path.join(root, "traj_data.json"))
        if len(traj_files) >= limit:
            break
    return traj_files


def load_traj_data(json_path: str) -> Optional[Dict]:
    """加载一个 traj_data.json 并提取关键信息。"""
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data["_json_path"] = json_path
        return data
    except Exception as e:
        print(f"  [WARN] 无法加载 {json_path}: {e}")
        return None


def _normalize_task_type(task_type: str) -> str:
    task_type = str(task_type or "").strip()
    if task_type in ALFWORLD_TASK_TYPES:
        return task_type
    return "pick_and_place_simple"


def _stable_int(text: str) -> int:
    """Stable small hash independent of Python's randomized hash seed."""
    return sum((i + 1) * ord(ch) for i, ch in enumerate(str(text)))


def _task_desc_from_path(json_path: str, task_type: str) -> str:
    """Recover a readable ALFWorld task goal from the parent trajectory path."""
    if not json_path:
        return ""
    parent = Path(json_path).parent.parent.name
    if not parent or "-" not in parent:
        return ""

    parts = parent.split("-")
    if len(parts) < 3:
        return ""
    parsed_type = _normalize_task_type(parts[0])
    task_type = _normalize_task_type(task_type or parsed_type)
    obj = parts[1].lower() if len(parts) > 1 else TASK_OBJECTS[task_type][0]
    recep = parts[3].lower() if len(parts) > 3 and parts[3] != "None" else TASK_OBJECTS[task_type][-1]

    if task_type == "pick_two_obj_and_place":
        second = parts[2].lower() if len(parts) > 2 and parts[2] != "None" else "another object"
        return f"put two objects ({obj}, {second}) in/on {recep}"
    if task_type == "pick_clean_then_place_in_recep":
        return f"clean {obj} and put it in/on {recep}"
    if task_type == "pick_heat_then_place_in_recep":
        return f"heat {obj} and put it in/on {recep}"
    if task_type == "pick_cool_then_place_in_recep":
        return f"cool {obj} and put it in/on {recep}"
    if task_type == "look_at_obj_in_light":
        return f"look at {obj} under the light"
    return f"put {obj} in/on {recep}"


def _default_task_desc(task_type: str) -> str:
    normalized = _normalize_task_type(task_type)
    objs = TASK_OBJECTS[normalized]
    if normalized == "pick_two_obj_and_place":
        return f"put {objs[0]} and {objs[1]} in/on {objs[2]}"
    if normalized == "pick_clean_then_place_in_recep":
        return f"clean {objs[0]} with {objs[1]} and put it in/on {objs[2]}"
    if normalized == "pick_heat_then_place_in_recep":
        return f"heat {objs[0]} with {objs[1]} and put it in/on {objs[2]}"
    if normalized == "pick_cool_then_place_in_recep":
        return f"cool {objs[0]} with {objs[1]} and put it in/on {objs[2]}"
    if normalized == "look_at_obj_in_light":
        return f"turn on {objs[1]} and look at {objs[0]}"
    return f"put {objs[0]} in/on {objs[1]}"


def extract_task_info(traj_data: Dict) -> Dict[str, Any]:
    """从 traj_data.json 提取用于构建事件流的任务信息。"""
    task_type = traj_data.get("task_type", "unknown")
    task_desc = ""
    template = traj_data.get("template", {})
    if isinstance(template, dict):
        task_desc = template.get("task_desc", "")
    if not task_desc:
        annotations = traj_data.get("turk_annotations", {})
        anns = annotations.get("anns", []) if isinstance(annotations, dict) else []
        if anns and isinstance(anns[0], dict):
            high_descs = anns[0].get("high_descs", [])
            first_high = high_descs[0] if isinstance(high_descs, list) and high_descs else ""
            task_desc = anns[0].get("task_desc", "") or first_high

    plan = traj_data.get("plan", {})
    high_pddl = plan.get("high_pddl", []) if isinstance(plan, dict) else []
    low_actions = plan.get("low_actions", []) if isinstance(plan, dict) else []

    pddl_params = traj_data.get("pddl_params", {})
    if not task_desc:
        task_desc = _task_desc_from_path(traj_data.get("_json_path", ""), task_type)
    if not task_desc:
        task_desc = _default_task_desc(task_type)

    return {
        "task_type": task_type,
        "task_desc": task_desc,
        "high_pddl": high_pddl,
        "low_actions": low_actions,
        "pddl_params": pddl_params,
        "task_id": traj_data.get("task_id", "unknown"),
    }


# ===========================================================================
# 合成 ALFWorld 文本观测
# ===========================================================================

def _recep_objects(recep_name: str, step_idx: int) -> str:
    """生成类似 'On the cabinet 1, you see a mug 1, a plate 2.' 的文本。"""
    objects_map = {
        "countertop 1": ["a mug 1", "a bowl 1", "a saltshaker 1", "a lettuce 1"],
        "cabinet 1": ["a plate 1", "a mug 2", "a cup 1"],
        "fridge 1": ["a tomato 1", "a potato 1", "an apple 1", "a lettuce 2"],
        "sinkbasin 1": ["a sponge 1", "a soapbottle 1"],
        "microwave 1": ["a mug 3", "a bowl 2"],
        "desk 1": ["a pencil 1", "a book 1", "an alarmclock 1"],
        "diningtable 1": ["a plate 2", "a fork 1", "a knife 1"],
        "shelf 1": ["a book 2", "a cellphone 1", "a creditcard 1"],
    }
    objs = objects_map.get(recep_name, ["a mug 1"])
    rng = random.Random(step_idx + _stable_int(recep_name) % 10000)
    n = rng.randint(2, len(objs))
    visible = rng.sample(objs, n)
    return "On the %s, you see %s." % (recep_name, ", ".join(visible))


def _recep_closed(recep_name: str) -> str:
    """生成容器开/关状态。"""
    closed_receps = {"cabinet 1", "fridge 1", "microwave 1"}
    if recep_name in closed_receps:
        return "The %s is closed." % recep_name
    return ""


def generate_alfworld_obs(
    task_info: Dict,
    step: int,
    location: str,
    action: str,
    action_success: bool,
) -> str:
    """生成单步 ALFWorld 文本观测。"""
    task_desc = task_info.get("task_desc", "find and put a mug on the countertop")

    if step == 0:
        return (
            "-= Welcome to TextWorld, ALFRED! =-\n\n"
            "You are in the middle of a room. Looking quickly around you, you see "
            "a cabinet 1, a countertop 1, a fridge 1, a sinkbasin 1, a microwave 1.\n\n"
            "Your task is to: %s" % task_desc
        )

    loc_id = _stable_int(location) % 8
    lines = ["You arrive at loc %d." % loc_id]

    closed_str = _recep_closed(location)
    if closed_str:
        lines.append(" " + closed_str)
    lines.append(" " + _recep_objects(location, step))

    if not action_success:
        lines.append(" Nothing happens.")

    return "\n".join(lines)


def generate_action_result(action: str, success: bool) -> str:
    """生成动作执行结果的文本。"""
    if success:
        return "action executed successfully"
    else:
        return "action failed: nothing happens"


def _action_keyword(action: str) -> str:
    action = action.lower()
    if action in {"noop", "no_op", "no-op", "wait", "idle", "skip"}:
        return "noop"
    if action in {"stop", "finish", "terminate", "end"}:
        return "terminate"
    low_level_aliases = {
        "pickupobject": "pick",
        "putobject": "put",
        "openobject": "open",
        "closeobject": "close",
        "toggleobjecton": "toggle",
        "toggleobjectoff": "toggle",
        "cleanobject": "clean",
        "heatobject": "heat",
        "coolobject": "cool",
        "moveahead": "goto",
        "rotateright": "look",
        "rotateleft": "look",
        "lookup": "look",
        "lookdown": "look",
    }
    for alias, keyword in low_level_aliases.items():
        if alias in action:
            return keyword
    for keyword in ["goto", "open", "close", "pick", "put", "clean", "heat", "cool", "toggle", "look"]:
        if keyword in action:
            return keyword
    return "look"


def _extract_object_from_action(action: str) -> str:
    lowered = action.lower()
    for obj in ["mug", "apple", "potato", "tomato", "soapbottle", "spraybottle", "alarmclock", "desklamp", "book", "plate"]:
        if obj in lowered:
            return obj
    return "object"


def _success_decision(task_type: str, step_idx: int, keyword: str, rng: random.Random) -> bool:
    if step_idx == 0:
        return True
    if keyword in {"goto", "look", "toggle"}:
        return True
    if keyword in {"open", "close"}:
        return rng.random() > 0.12
    if task_type in {"pick_clean_then_place_in_recep", "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep"} and keyword in {"clean", "heat", "cool"}:
        return rng.random() > 0.2
    return rng.random() > 0.08


def _task_state_snapshot(task_type: str) -> Dict[str, Any]:
    if task_type == "pick_clean_then_place_in_recep":
        return {"object": "apple 1", "source": "countertop 1", "target": "fridge 1", "extra_target": None}
    if task_type == "pick_heat_then_place_in_recep":
        return {"object": "potato 1", "source": "countertop 1", "target": "countertop 1", "extra_target": "microwave 1"}
    if task_type == "pick_cool_then_place_in_recep":
        return {"object": "tomato 1", "source": "countertop 1", "target": "countertop 1", "extra_target": "fridge 1"}
    if task_type == "look_at_obj_in_light":
        return {"object": "alarmclock 1", "source": "desk 1", "target": "desk 1", "extra_target": "desklamp 1"}
    if task_type == "pick_two_obj_and_place":
        return {"object": "soapbottle 1", "source": "cabinet 1", "target": "diningtable 1", "extra_object": "spraybottle 1"}
    return {"object": "mug 1", "source": "cabinet 1", "target": "countertop 1"}


def _format_high_pddl_action(item: Any) -> str:
    """Best-effort conversion of ALFWorld high-level PDDL entries to text."""
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        return str(item)

    discrete = item.get("discrete_action") if isinstance(item.get("discrete_action"), dict) else {}
    action = (
        discrete.get("action")
        or item.get("action")
        or item.get("planner_action")
        or item.get("high_idx")
        or ""
    )
    args = discrete.get("args") or item.get("args") or item.get("parameters") or []
    if isinstance(args, dict):
        args = list(args.values())
    if not isinstance(args, list):
        args = [args]
    parts = [str(action)] + [str(a) for a in args if a is not None]
    return " ".join(p for p in parts if p).strip()


def _is_low_level_only(actions: List[str]) -> bool:
    """Detect AI2Thor motor-control traces that hide task semantics."""
    if not actions:
        return False
    semantic_keywords = {"pickupobject", "putobject", "openobject", "closeobject", "toggleobject", "cleanobject", "heatobject", "coolobject"}
    motor_keywords = {"moveahead", "rotateright", "rotateleft", "lookup", "lookdown"}
    lowered = [a.lower() for a in actions]
    semantic_count = sum(any(k in a for k in semantic_keywords) for a in lowered)
    motor_count = sum(any(k in a for k in motor_keywords) for a in lowered)
    return motor_count >= max(3, semantic_count * 3)


def _maybe_repeat_for_demo(actions: List[str], max_steps: int, enabled: bool) -> Tuple[List[str], bool]:
    """Repeat a short action plan only when the caller explicitly asks for a demo trace."""
    if not enabled or not actions or len(actions) >= max_steps:
        return actions[:max_steps], False
    repeated = list(actions)
    while len(repeated) < max_steps:
        repeated.extend(actions)
    return repeated[:max_steps], True


def _make_task_actions(
    task_type: str,
    high_pddl: List[Any],
    low_actions: List[Any],
    max_steps: int,
    repeat_actions_for_demo: bool = False,
) -> ActionSelection:
    normalized_task = _normalize_task_type(task_type)
    if high_pddl:
        actions = [_format_high_pddl_action(item) for item in high_pddl]
        actions = [a for a in actions if a]
        if actions:
            actions, repeated = _maybe_repeat_for_demo(actions, max_steps, repeat_actions_for_demo)
            return ActionSelection(
                actions=actions,
                source="high_pddl_repeated" if repeated else "high_pddl",
                repeated=repeated,
            )

    if low_actions:
        actions = []
        for la in low_actions:
            if isinstance(la, dict):
                api_action = la.get("api_action", la.get("action", ""))
                if api_action:
                    actions.append(str(api_action))
            else:
                actions.append(str(la))
            if len(actions) >= max_steps:
                break
        if len(actions) >= 4 and not _is_low_level_only(actions):
            actions, repeated = _maybe_repeat_for_demo(actions, max_steps, repeat_actions_for_demo)
            return ActionSelection(
                actions=actions,
                source="low_actions_repeated" if repeated else "low_actions",
                repeated=repeated,
            )
    pattern = DEFAULT_TASK_PATTERNS.get(normalized_task, DEFAULT_TASK_PATTERNS["pick_and_place_simple"])
    actions, repeated = _maybe_repeat_for_demo(pattern, max_steps, repeat_actions_for_demo)
    warnings = ["fell back to synthetic default pattern"]
    if low_actions:
        warnings.append("low_actions looked motor-only or lacked high-level semantics")
    return ActionSelection(
        actions=actions,
        source="synthetic_repeated" if repeated else "synthetic",
        warnings=warnings,
        repeated=repeated,
    )


def _entity_for_action(keyword: str, raw_action: str, current_location: str, object_name: str) -> str:
    """Choose the primary ALFWorld entity from the action, not the observation."""
    lowered = raw_action.lower()
    if keyword in {"pick", "put", "clean", "heat", "cool"}:
        obj = object_name if object_name.lower() in lowered else _extract_object_from_action(raw_action)
        return obj if obj != "object" else object_name
    if keyword == "toggle":
        if "desklamp" in lowered:
            return "desklamp 1"
        return "light"
    if keyword in {"goto", "open", "close", "look"}:
        for loc in LOCATIONS + ["desklamp 1"]:
            if loc.split()[0] in lowered or loc in lowered:
                return loc
        return current_location
    return current_location or object_name


def _refresh_structured_tags(structured: StructuredEvent, extra_tags: Optional[List[str]] = None) -> StructuredEvent:
    """Rebuild a StructuredEvent so Flag-derived tags match edited fields."""
    structural_prefixes = ("entity:", "act:", "outcome:")
    retained = [t for t in structured.tags if not str(t).startswith(structural_prefixes)]
    tags = sorted(set(retained) | set(extra_tags or []))
    return StructuredEvent(
        time=structured.time,
        entity=structured.entity,
        act_type=structured.act_type,
        outcome_type=structured.outcome_type,
        delta_s=structured.delta_s,
        tags=tags,
    )


# ===========================================================================
# 从 traj_data.json 构建 ALFWorld 事件流
# ===========================================================================

def build_alfworld_event_stream(
    task_info: Dict,
    max_steps: int = 15,
    failure_prob: float = 0.1,
    seed: int = 42,
    annotator: Optional[EventAnnotator] = None,
    model_driven_phi: bool = False,
    repeat_actions_for_demo: bool = False,
) -> Tuple[EventStream, str, List[str], Dict[str, Any]]:
    """
    基于 traj_data.json 中的任务信息，构建一个合成但逼真的 ALFWorld 事件流。

    返回: (event_stream, task_desc, action_log, audit)
    """
    rng = random.Random(seed)
    task_desc = task_info.get("task_desc", "find and put a mug on the countertop")
    high_pddl = task_info.get("high_pddl", [])
    low_actions = task_info.get("low_actions", [])
    task_type = _normalize_task_type(task_info.get("task_type", ""))

    action_selection = _make_task_actions(
        task_type,
        high_pddl,
        low_actions,
        max_steps,
        repeat_actions_for_demo=repeat_actions_for_demo,
    )
    raw_actions = action_selection.actions
    actual_steps = len(raw_actions)

    annotator = annotator or EventAnnotator()
    stream = EventStream(batch_size=1)
    action_log = []
    state = _task_state_snapshot(task_type)
    current_location = "" if model_driven_phi else state.get("source", "countertop 1")
    object_name = "" if model_driven_phi else state.get("object", "object")
    extra_target = None if model_driven_phi else state.get("extra_target")
    extra_object = "" if model_driven_phi else state.get("extra_object", "")
    opened = set()
    held_objects = []
    completed = False

    for i, raw_action in enumerate(raw_actions):
        keyword = _action_keyword(raw_action)
        detected_action = keyword
        is_success = _success_decision(task_type, i, keyword, rng) and (rng.random() > failure_prob)
        previous_location = current_location

        if keyword == "goto":
            if "cabinet" in raw_action:
                current_location = "cabinet 1"
            elif "fridge" in raw_action:
                current_location = "fridge 1"
            elif "sink" in raw_action:
                current_location = "sinkbasin 1"
            elif "microwave" in raw_action:
                current_location = "microwave 1"
            elif "desk" in raw_action:
                current_location = "desk 1"
            elif "diningtable" in raw_action:
                current_location = "diningtable 1"
            elif "shelf" in raw_action:
                current_location = "shelf 1"
            else:
                current_location = (current_location or "unknown") if model_driven_phi else rng.choice(LOCATIONS)
        elif keyword == "open" and is_success:
            if current_location:
                opened.add(current_location)
        elif keyword == "close" and is_success:
            if current_location in opened:
                opened.remove(current_location)
        elif keyword == "pick" and is_success:
            held_objects.append(object_name if object_name in raw_action else _extract_object_from_action(raw_action))
        elif keyword == "put" and is_success:
            if held_objects:
                held_objects.pop(0)
            if i >= actual_steps - 1:
                completed = True
        elif keyword in {"clean", "heat", "cool"} and is_success:
            completed = completed or False

        if model_driven_phi:
            obs_text = (
                f"ALFWorld task: {task_desc}\n"
                f"Step {i} action: {raw_action}\n"
                "Use the action string as the primary source for object and location semantics."
            )
        else:
            obs_text = generate_alfworld_obs(task_info, i, current_location, raw_action, is_success)
        if i > 0 and not model_driven_phi:
            visible = _recep_objects(current_location, i)
            if object_name not in visible:
                visible += f" You still remember the target object {object_name}."
            if extra_target:
                visible += f" You can also navigate to {extra_target}."
            if held_objects:
                visible += f" You are holding {', '.join(held_objects)}."
            if opened:
                visible += f" Open containers: {', '.join(sorted(opened))}."
            if not is_success:
                visible += " The last attempt did not change the scene."
            if i == actual_steps - 1 and not completed:
                visible += " The task is not finished yet."
            if i == actual_steps - 1 and completed:
                visible += " The task goal is satisfied."
            obs_text = obs_text + "\n" + visible

        result_text = generate_action_result(raw_action, is_success)

        is_terminal = i == actual_steps - 1
        is_noop = keyword == "noop"

        raw_event = RawEvent(
            o_t=obs_text,
            a_t=raw_action,
            y_t=result_text,
            r_t=1.0 if is_success else 0.0,
            m_t={
                "step": i,
                "location": current_location,
                "action_type": detected_action,
                "action_label": raw_action,
                "task_type": task_type,
                "task_desc": task_desc,
                "action_source": action_selection.source,
                "timestamp": float(i),
                "is_terminal": is_terminal,
                "is_noop": is_noop,
                "task_goal": task_desc,
            },
        )
        structured = annotator(raw_event)
        if not model_driven_phi:
            structured.entity = _entity_for_action(keyword, raw_action, current_location, object_name)
        # Tags and delta_s are now managed by the annotator / model prompt.
        # Only keep dataset-specific keyword tags here.
        extra_tags = [f"task:{task_type}", f"kw:{keyword}"]
        if is_terminal:
            extra_tags.append("terminal")
        if is_noop:
            extra_tags.append("noop")
        structured.tags = sorted(set(structured.tags) | set(extra_tags))
        structured.action_label = raw_action
        structured.raw_action = raw_action
        structured.action_source = action_selection.source
        stream.append(raw_event, structured, env_idx=0)
        action_log.append(raw_action)

    if stream.steps_for(0) > 0:
        last_raw = stream.get_raw(0, -1)
        if completed:
            last_raw.r_t = 1.0
        else:
            last_raw.r_t = 0.0

    audit = {
        "action_source": action_selection.source,
        "action_source_repeated": action_selection.repeated,
        "fallback_warnings": action_selection.warnings,
        "phi_mode": "model" if model_driven_phi else "deterministic_fallback",
    }
    return stream, task_desc, action_log, audit


# ===========================================================================
# 预定义一组代表性的 ViewAction 用于展示
# ===========================================================================

def get_demo_view_actions() -> List[Tuple[str, ViewAction]]:
    """返回一组有代表性的视图动作组合，覆盖全部 4 种 V3 视图类型。"""
    actions = []

    actions.append((
        "01_temporaltrace_k1_medium",
        ViewAction(
            view_type=ViewType.TEMPORAL_TRACE,
            scope=ViewScope(time_window=TimeWindow.K1, outcome_filter=OutcomeFilter.ALL),
            granularity=Granularity.MEDIUM,
        ),
    ))
    actions.append((
        "02_temporaltrace_all_fine",
        ViewAction(
            view_type=ViewType.TEMPORAL_TRACE,
            scope=ViewScope(time_window=TimeWindow.ALL, outcome_filter=OutcomeFilter.ALL),
            granularity=Granularity.FINE,
        ),
    ))
    actions.append((
        "03_entitystate_k2_medium",
        ViewAction(
            view_type=ViewType.ENTITY_STATE,
            scope=ViewScope(time_window=TimeWindow.K2, outcome_filter=OutcomeFilter.ALL),
            granularity=Granularity.MEDIUM,
        ),
    ))
    actions.append((
        "04_entitystate_all_fine",
        ViewAction(
            view_type=ViewType.ENTITY_STATE,
            scope=ViewScope(time_window=TimeWindow.ALL, outcome_filter=OutcomeFilter.ALL),
            granularity=Granularity.FINE,
        ),
    ))
    actions.append((
        "05_actioneffect_all_medium",
        ViewAction(
            view_type=ViewType.ACTION_EFFECT,
            scope=ViewScope(time_window=TimeWindow.ALL, outcome_filter=OutcomeFilter.ALL),
            granularity=Granularity.MEDIUM,
        ),
    ))
    actions.append((
        "06_actioneffect_exception_fine",
        ViewAction(
            view_type=ViewType.ACTION_EFFECT,
            scope=ViewScope(time_window=TimeWindow.ALL, outcome_filter=OutcomeFilter.EXCEPTION),
            granularity=Granularity.FINE,
        ),
    ))
    actions.append((
        "07_dependencychain_all_medium",
        ViewAction(
            view_type=ViewType.DEPENDENCY_CHAIN,
            scope=ViewScope(time_window=TimeWindow.ALL, outcome_filter=OutcomeFilter.ALL),
            granularity=Granularity.MEDIUM,
        ),
    ))
    actions.append((
        "08_dependencychain_stateupdate_fine",
        ViewAction(
            view_type=ViewType.DEPENDENCY_CHAIN,
            scope=ViewScope(time_window=TimeWindow.ALL, outcome_filter=OutcomeFilter.STATE_UPDATE),
            granularity=Granularity.FINE,
        ),
    ))
    return actions


def _load_qwen_phi_model_fn(model_path: str, max_new_tokens: int = 256) -> Callable[[str], str]:
    """Load a local Qwen model as phi(prompt)->JSON text without downloading.

    Supports both pure-text Qwen models (AutoModelForCausalLM) and
    vision-language models like Qwen3-VL-2B-Instruct (Qwen3VLForConditionalGeneration).
    """
    if not model_path:
        raise ValueError("--qwen_model_path is required when --phi_backend qwen")
    if not os.path.exists(model_path):
        raise ValueError(f"Qwen model path does not exist: {model_path}")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Qwen backend requires local torch and transformers installs. "
            "Install them on the server or use --phi_backend none."
        ) from exc

    # Detect whether this is a vision-language model by checking config
    config_path = os.path.join(model_path, "config.json")
    is_vl_model = False
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            model_type = config.get("model_type", "")
            is_vl_model = "vl" in model_type.lower() or "vision" in model_type.lower()
        except Exception:
            pass

    if is_vl_model:
        try:
            from transformers import Qwen3VLForConditionalGeneration
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path,
                local_files_only=True,
                torch_dtype="auto",
                device_map="auto",
                trust_remote_code=True,
            )
            processor = AutoProcessor.from_pretrained(
                model_path,
                local_files_only=True,
                trust_remote_code=True,
            )
        except ImportError:
            raise RuntimeError(
                "Qwen3-VL model detected but transformers does not support it. "
                "Please upgrade transformers: pip install git+https://github.com/huggingface/transformers"
            )
        model.eval()

        def model_fn(prompt: str) -> str:
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            try:
                inputs = inputs.to(model.device)
            except Exception:
                pass
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            input_len = inputs["input_ids"].shape[-1]
            generated_ids = outputs[0][input_len:]
            result = processor.decode(generated_ids, skip_special_tokens=True)
            return result

        return model_fn
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )
        model.eval()

        def model_fn(prompt: str) -> str:
            messages = [{"role": "user", "content": prompt}]
            if hasattr(tokenizer, "apply_chat_template"):
                try:
                    text = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    text = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
            else:
                text = prompt
            inputs = tokenizer(text, return_tensors="pt")
            try:
                inputs = inputs.to(model.device)
            except Exception:
                pass
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            input_len = inputs["input_ids"].shape[-1]
            return tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)

        return model_fn


def _build_phi_annotator(args: argparse.Namespace) -> Tuple[EventAnnotator, bool]:
    """Create the event annotation function phi. Default path never loads a model."""
    if args.phi_backend == "none":
        return EventAnnotator(), False
    if args.phi_backend == "qwen":
        model_fn = _load_qwen_phi_model_fn(args.qwen_model_path, args.phi_max_new_tokens)
        return EventAnnotator(model_fn=model_fn, model_first=True, model_input="prompt"), True
    raise ValueError(f"Unsupported phi backend: {args.phi_backend}")


# ===========================================================================
# 主流程
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="测试 MemCompiler 光学视图编译器")
    parser.add_argument(
        "--data_dir", type=str, default="/home/Administrator/.cache/alfworld",
        help="ALFWorld 数据集目录路径",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./output_views",
        help="输出图片目录",
    )
    parser.add_argument(
        "--num_tasks", type=int, default=3,
        help="从数据集中选取的任务数量",
    )
    parser.add_argument(
        "--max_steps", type=int, default=24,
        help="每个任务最多使用的交互步数",
    )
    parser.add_argument(
        "--failure_prob", type=float, default=0.1,
        help="每步动作失败的概率 (0-1)，使事件流更多样",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="随机种子",
    )
    parser.add_argument(
        "--repeat_actions_for_demo", action="store_true",
        help="显式重复短动作计划以生成更长演示轨迹；默认不重复真实 high_pddl",
    )
    parser.add_argument(
        "--phi_backend", choices=["none", "qwen"], default="none",
        help="事件标注 φ 后端：none=确定性回退，qwen=本地 Qwen 小模型主解析",
    )
    parser.add_argument(
        "--qwen_model_path", type=str, default="",
        help="本地 Qwen 模型目录；只在 --phi_backend qwen 时使用，不会自动下载",
    )
    parser.add_argument(
        "--phi_max_new_tokens", type=int, default=256,
        help="Qwen φ 每步 JSON 输出的最大生成 token 数",
    )
    args = parser.parse_args()

    random.seed(args.seed)

    # 检查数据目录
    if not os.path.isdir(args.data_dir):
        print(f"[ERROR] 数据目录不存在: {args.data_dir}")
        print("请确认 ALFWorld 数据集路径。数据集通常位于:")
        print("  - /home/Administrator/.cache/alfworld")
        print("  - $ALFWORLD_DATA/json_2.1.1/")
        sys.exit(1)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 1) 查找 traj_data.json 文件
    print("=" * 70)
    print("MemCompiler 光学视图编译器 - ALFWorld 测试")
    print("=" * 70)
    print(f"\n[1] 扫描数据集目录: {args.data_dir}")
    traj_files = find_traj_files(args.data_dir, limit=args.num_tasks * 3)
    print(f"    找到 {len(traj_files)} 个 traj_data.json 文件")

    if not traj_files:
        print("[ERROR] 未找到任何 traj_data.json 文件。请检查数据目录路径。")
        print("提示: 数据集可能在 json_2.1.1/train/ 子目录下。")
        sys.exit(1)

    # 随机选取 num_tasks 个
    selected_files = random.sample(traj_files, min(args.num_tasks, len(traj_files)))

    # 2) 创建 φ 与编译器。Qwen 仅用于 φ，不会自动下载模型。
    print("\n[2] 初始化事件标注 φ 与 OpticCompiler")
    try:
        phi_annotator, model_driven_phi = _build_phi_annotator(args)
    except (RuntimeError, ValueError) as exc:
        print(f"[ERROR] 初始化 φ 失败: {exc}")
        sys.exit(1)
    if model_driven_phi:
        print(f"    φ backend: qwen (local path: {args.qwen_model_path})")
    else:
        print("    φ backend: none (deterministic fallback; no model loaded)")
    compiler = OpticCompiler(model_fn=None)

    # 3) 获取演示视图动作
    demo_actions = get_demo_view_actions()
    print(f"    共 {len(demo_actions)} 种视图配置需要编译")

    # 4) 逐个任务处理
    total_images = 0
    for task_idx, json_path in enumerate(selected_files):
        print(f"\n{'─' * 70}")
        print(f"[3.{task_idx + 1}] 处理任务: {os.path.basename(os.path.dirname(json_path))}")

        traj_data = load_traj_data(json_path)
        if traj_data is None:
            continue

        task_info = extract_task_info(traj_data)
        task_desc = task_info["task_desc"]
        task_type = task_info["task_type"]
        print(f"    任务类型: {task_type}")
        print(f"    任务描述: {task_desc[:80]}...")

        # 构建事件流
        stream, used_task_desc, action_log, audit = build_alfworld_event_stream(
            task_info,
            max_steps=args.max_steps,
            failure_prob=args.failure_prob,
            seed=args.seed + task_idx,
            annotator=phi_annotator,
            model_driven_phi=model_driven_phi,
            repeat_actions_for_demo=args.repeat_actions_for_demo,
        )
        n_events = stream.steps_for(0)
        print(f"    构建事件流: {n_events} 个事件")
        print(f"    action_source: {audit['action_source']} | phi_mode: {audit['phi_mode']}")
        for warning in audit.get("fallback_warnings", []):
            print(f"      [WARN] {warning}")
        for j, act in enumerate(action_log):
            print(f"      step {j}: {act}")

        # 为这个任务创建子目录
        task_dir = os.path.join(
            args.output_dir,
            f"task_{task_idx + 1:02d}_{task_type}",
        )
        os.makedirs(task_dir, exist_ok=True)

        # 保存任务信息
        info_path = os.path.join(task_dir, "task_info.json")
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump({
                "task_id": task_info["task_id"],
                "task_type": task_type,
                "task_desc": used_task_desc,
                "n_events": n_events,
                "actions": action_log,
                "action_source": audit["action_source"],
                "phi_mode": audit["phi_mode"],
                "fallback_warnings": audit.get("fallback_warnings", []),
                "json_path": json_path,
            }, f, ensure_ascii=False, indent=2)

        # 5) 编译所有视图
        print(f"\n    编译视图...")
        current_obs = stream.get_raw(0, -1).o_t if n_events > 0 else ""
        for view_label, view_action in demo_actions:
            try:
                image = compiler.compile(
                    stream,
                    view_action,
                    env_idx=0,
                    observation=current_obs,
                    task_goal=used_task_desc,
                )

                output_path = os.path.join(task_dir, f"{view_label}.png")
                image.save(output_path)
                total_images += 1

                # 也打印 token 估计
                est_tokens = compiler.estimate_tokens(stream, view_action, env_idx=0)
                print(f"      [OK] {view_label}.png  (est. {est_tokens:.0f} visual tokens, "
                      f"{image.width}x{image.height})")

            except Exception as e:
                print(f"      [ERR] {view_label}: {e}")

    # 6) 总结
    print(f"\n{'=' * 70}")
    print(f"完成! 共生成 {total_images} 张图片")
    print(f"输出目录: {os.path.abspath(args.output_dir)}")
    print(f"\n目录结构:")
    for root, dirs, files in os.walk(args.output_dir):
        level = root.replace(args.output_dir, "").count(os.sep)
        indent = "  " * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = "  " * (level + 1)
        for f in sorted(files):
            size = os.path.getsize(os.path.join(root, f))
            print(f"{subindent}{f}  ({size:,} bytes)")

    print(f"\n{'=' * 70}")
    print("提示: 将输出目录下载到本地即可查看生成的视图图片。")


if __name__ == "__main__":
    main()
