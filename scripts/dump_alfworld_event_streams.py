#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_system.event_stream.events import RawEvent, StateDiff, StructuredEvent
from scripts.test_compiler_on_alfworld import (
    _build_phi_annotator,
    build_alfworld_event_stream,
    extract_task_info,
    find_traj_files,
    load_traj_data,
)


def _flag_names(flag_value: Any) -> list[str]:
    names = []
    enum_cls = type(flag_value)
    try:
        members = list(enum_cls)
    except TypeError:
        members = []
    for member in members:
        if member and flag_value & member:
            names.append(member.name.lower())
    return names


def _state_diff_to_dict(sd: StateDiff) -> dict[str, Any]:
    return {
        "key": sd.key,
        "old_value": sd.old_value,
        "new_value": sd.new_value,
        "text": str(sd),
    }


def _raw_event_to_dict(raw: RawEvent, step_idx: int) -> dict[str, Any]:
    return {
        "step": step_idx,
        "observation": raw.o_t,
        "action": raw.a_t,
        "result": raw.y_t,
        "reward": raw.r_t,
        "metadata": raw.m_t,
    }


def _structured_event_to_dict(structured: StructuredEvent, step_idx: int) -> dict[str, Any]:
    return {
        "step": step_idx,
        "time": structured.time,
        "entity": structured.entity,
        "act_type": _flag_names(structured.act_type),
        "outcome_type": _flag_names(structured.outcome_type),
        "delta_s": [_state_diff_to_dict(sd) for sd in structured.delta_s],
        "tags": list(structured.tags),
        "action_label": getattr(structured, "action_label", ""),
        "raw_action": getattr(structured, "raw_action", ""),
        "action_source": getattr(structured, "action_source", ""),
    }


def _paired_event_to_dict(raw: RawEvent, structured: StructuredEvent, step_idx: int) -> dict[str, Any]:
    return {
        "step": step_idx,
        "raw_event": _raw_event_to_dict(raw, step_idx),
        "structured_event": _structured_event_to_dict(structured, step_idx),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 ALFWorld 原始事件流与结构化事件流，供人工核对")
    parser.add_argument(
        "--data_dir", type=str, default="/home/Administrator/.cache/alfworld",
        help="ALFWorld 数据集目录路径",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./output_event_dumps",
        help="导出目录",
    )
    parser.add_argument(
        "--num_tasks", type=int, default=3,
        help="抽样导出的任务数",
    )
    parser.add_argument(
        "--max_steps", type=int, default=24,
        help="每个任务最多事件步数",
    )
    parser.add_argument(
        "--failure_prob", type=float, default=0.1,
        help="每步动作失败概率",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="随机种子",
    )
    parser.add_argument(
        "--repeat_actions_for_demo", action="store_true",
        help="是否重复短动作计划以凑满更长轨迹",
    )
    parser.add_argument(
        "--phi_backend", choices=["none", "qwen"], default="none",
        help="事件标注 φ 后端",
    )
    parser.add_argument(
        "--qwen_model_path", type=str, default="",
        help="本地 Qwen 模型目录；只在 --phi_backend qwen 时使用",
    )
    parser.add_argument(
        "--phi_max_new_tokens", type=int, default=256,
        help="Qwen φ 每步 JSON 输出的最大生成 token 数",
    )
    args = parser.parse_args()

    random.seed(args.seed)

    if not os.path.isdir(args.data_dir):
        print(f"[ERROR] 数据目录不存在: {args.data_dir}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("导出 ALFWorld 原始事件流 / 结构化事件流")
    print("=" * 70)
    print(f"\n[1] 扫描数据集目录: {args.data_dir}")

    traj_files = find_traj_files(args.data_dir, limit=args.num_tasks * 3)
    print(f"    找到 {len(traj_files)} 个 traj_data.json 文件")
    if not traj_files:
        print("[ERROR] 未找到任何 traj_data.json 文件")
        sys.exit(1)

    selected_files = random.sample(traj_files, min(args.num_tasks, len(traj_files)))

    print("\n[2] 初始化事件标注 φ")
    try:
        phi_annotator, model_driven_phi = _build_phi_annotator(args)
    except (RuntimeError, ValueError) as exc:
        print(f"[ERROR] 初始化 φ 失败: {exc}")
        sys.exit(1)

    if model_driven_phi:
        print(f"    φ backend: qwen (local path: {args.qwen_model_path})")
    else:
        print("    φ backend: none (deterministic fallback)")

    exported_tasks = 0
    for task_idx, json_path in enumerate(selected_files):
        print(f"\n{'─' * 70}")
        print(f"[3.{task_idx + 1}] 处理任务: {os.path.basename(os.path.dirname(json_path))}")
        traj_data = load_traj_data(json_path)
        if traj_data is None:
            continue

        task_info = extract_task_info(traj_data)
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

        task_dir = os.path.join(
            args.output_dir,
            f"task_{task_idx + 1:02d}_{task_info['task_type']}",
        )
        os.makedirs(task_dir, exist_ok=True)

        raw_events = []
        structured_events = []
        paired_events = []
        for step_idx in range(n_events):
            raw = stream.get_raw(0, step_idx)
            structured = stream.get_structured(0, step_idx)
            raw_dict = _raw_event_to_dict(raw, step_idx)
            structured_dict = _structured_event_to_dict(structured, step_idx)
            raw_events.append(raw_dict)
            structured_events.append(structured_dict)
            paired_events.append(_paired_event_to_dict(raw, structured, step_idx))

        summary = {
            "task_id": task_info["task_id"],
            "task_type": task_info["task_type"],
            "task_desc": used_task_desc,
            "json_path": json_path,
            "n_events": n_events,
            "actions": action_log,
            "action_source": audit["action_source"],
            "action_source_repeated": audit.get("action_source_repeated", False),
            "phi_mode": audit["phi_mode"],
            "fallback_warnings": audit.get("fallback_warnings", []),
            "phi_backend": args.phi_backend,
            "model_path": args.qwen_model_path if args.phi_backend == "qwen" else "",
        }

        with open(os.path.join(task_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        with open(os.path.join(task_dir, "raw_events.json"), "w", encoding="utf-8") as f:
            json.dump(raw_events, f, ensure_ascii=False, indent=2)
        with open(os.path.join(task_dir, "structured_events.json"), "w", encoding="utf-8") as f:
            json.dump(structured_events, f, ensure_ascii=False, indent=2)
        with open(os.path.join(task_dir, "paired_events.json"), "w", encoding="utf-8") as f:
            json.dump(paired_events, f, ensure_ascii=False, indent=2)

        print(f"    [OK] 已导出到: {task_dir}")
        exported_tasks += 1

    print(f"\n{'=' * 70}")
    print(f"完成! 共导出 {exported_tasks} 个任务")
    print(f"输出目录: {os.path.abspath(args.output_dir)}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
