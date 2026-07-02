#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert offline Mind2Web JSON splits into MemCompiler reference trajectory JSONL.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mind2web-data", type=Path, required=True, help="Mind2Web dataset root directory.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train"],
        choices=["train", "test_task", "test_website", "test_domain"],
        help="Mind2Web splits to include.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output trajectory JSONL path.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of tasks to convert.")
    parser.add_argument("--start-index", type=int, default=0, help="Skip the first N tasks after sorting.")
    parser.add_argument("--max-steps-per-task", type=int, default=None)
    parser.add_argument("--include-raw-html", action="store_true")
    parser.add_argument("--indent", type=int, default=None, help="Unused for JSONL, kept for CLI consistency.")
    return parser.parse_args()


def iter_split_files(root: Path, split: str) -> List[Path]:
    if split == "train":
        split_dir = root / "data" / "train"
        pattern = "train_*.json"
    else:
        split_dir = root / split
        pattern = f"{split}_*.json"
    return sorted(split_dir.glob(pattern))


def load_json_file(path: Path) -> List[Mapping[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, Mapping)]
    if isinstance(data, Mapping):
        for key in ("data", "records", "items"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, Mapping)]
    raise ValueError(f"Unsupported Mind2Web file structure: {path}")


def truncate_text(value: Any, max_chars: int) -> str:
    text = "" if value is None else str(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def choose_target(candidates: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not candidates:
        return {}
    original = [item for item in candidates if bool(item.get("is_original_target"))]
    if original:
        return dict(original[0])
    top_level = [item for item in candidates if bool(item.get("is_top_level_target"))]
    if top_level:
        return dict(top_level[0])
    return dict(candidates[0])


def parse_attributes(raw_attributes: Any) -> Dict[str, Any]:
    if isinstance(raw_attributes, Mapping):
        return dict(raw_attributes)
    if not raw_attributes:
        return {}
    try:
        parsed = json.loads(raw_attributes)
    except Exception:
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def build_reference_action(step: Mapping[str, Any], target: Mapping[str, Any]) -> Dict[str, Any]:
    operation = step.get("operation") or {}
    op = str(operation.get("op") or "").strip().lower()
    value = operation.get("value")
    attributes = parse_attributes(target.get("attributes"))
    target_text = " ".join(
        str(part).strip()
        for part in [
            target.get("tag"),
            attributes.get("title"),
            attributes.get("aria-label"),
            attributes.get("name"),
            attributes.get("placeholder"),
            attributes.get("value"),
            attributes.get("text"),
            attributes.get("alt"),
            target.get("backend_node_id"),
        ]
        if part is not None and str(part).strip()
    ).strip()
    return {
        "action_type": op or "click",
        "target": target_text or None,
        "value": value if value not in (None, "") else None,
    }


def serialize_candidate(item: Mapping[str, Any], include_flags: bool = False) -> Dict[str, Any]:
    payload = {
        "backend_node_id": item.get("backend_node_id"),
        "tag": item.get("tag"),
        "attributes": parse_attributes(item.get("attributes")),
    }
    if include_flags:
        payload["is_original_target"] = bool(item.get("is_original_target"))
        payload["is_top_level_target"] = bool(item.get("is_top_level_target"))
    return payload


def extract_candidate_html_windows(
    cleaned_html: str,
    candidates: Sequence[Mapping[str, Any]],
    chars_before: int = 1200,
    chars_after: int = 2000,
    max_snippets: int = 12,
) -> List[Dict[str, Any]]:
    if not cleaned_html:
        return []
    snippets: List[Dict[str, Any]] = []
    seen_ranges = set()
    for item in candidates[:max_snippets]:
        backend_node_id = str(item.get("backend_node_id") or "").strip()
        if not backend_node_id:
            continue
        marker = f'backend_node_id="{backend_node_id}"'
        marker_pos = cleaned_html.find(marker)
        if marker_pos < 0:
            continue
        start = max(0, marker_pos - chars_before)
        end = min(len(cleaned_html), marker_pos + len(marker) + chars_after)
        key = (start, end)
        if key in seen_ranges:
            continue
        seen_ranges.add(key)
        snippets.append(
            {
                "backend_node_id": backend_node_id,
                "snippet": cleaned_html[start:end],
            }
        )
    return snippets


def build_observation(step: Mapping[str, Any], include_raw_html: bool) -> str:
    operation = step.get("operation") or {}
    pos_candidates = [item for item in (step.get("pos_candidates") or []) if isinstance(item, Mapping)]
    neg_candidates = [item for item in (step.get("neg_candidates") or []) if isinstance(item, Mapping)]
    current_target = choose_target(pos_candidates)
    cleaned_html = str(step.get("cleaned_html") or "")
    candidate_context_snippets = extract_candidate_html_windows(
        cleaned_html,
        [*pos_candidates[:10], *neg_candidates[:20]],
    )
    payload: Dict[str, Any] = {
        "html_context_mode": "candidate_windows",
        "html_context": candidate_context_snippets,
        "operation_hint": {
            "op": operation.get("op"),
            "value": operation.get("value"),
        },
        "positive_candidates": [serialize_candidate(item, include_flags=True) for item in pos_candidates[:10]],
        "negative_candidates": [serialize_candidate(item) for item in neg_candidates[:20]],
        "chosen_target": serialize_candidate(current_target),
        "html_stats": {
            "original_cleaned_html_chars": len(cleaned_html),
            "snippet_count": len(candidate_context_snippets),
            "snippet_chars": sum(len(item.get("snippet") or "") for item in candidate_context_snippets),
        },
    }
    if include_raw_html:
        payload["raw_html"] = step.get("raw_html") or ""
    return json.dumps(payload, ensure_ascii=False)


def build_result(step: Mapping[str, Any], target: Mapping[str, Any]) -> str:
    operation = step.get("operation") or {}
    payload = {
        "executed_operation": operation,
        "target": {
            "backend_node_id": target.get("backend_node_id"),
            "tag": target.get("tag"),
            "attributes": parse_attributes(target.get("attributes")),
        },
        "action_uid": step.get("action_uid"),
    }
    return json.dumps(payload, ensure_ascii=False)


def convert_task(task: Mapping[str, Any], split: str, include_raw_html: bool, max_steps_per_task: Optional[int]) -> Dict[str, Any]:
    annotation_id = str(task.get("annotation_id") or "")
    website = str(task.get("website") or "")
    domain = str(task.get("domain") or "")
    subdomain = str(task.get("subdomain") or "")
    goal = str(task.get("confirmed_task") or "")
    raw_steps = task.get("actions") or []
    if not isinstance(raw_steps, list):
        raw_steps = []
    if max_steps_per_task is not None:
        raw_steps = raw_steps[:max_steps_per_task]
    steps: List[Dict[str, Any]] = []
    action_reprs = task.get("action_reprs") or []
    for idx, step in enumerate(raw_steps):
        if not isinstance(step, Mapping):
            continue
        pos_candidates = step.get("pos_candidates") or []
        target = choose_target([item for item in pos_candidates if isinstance(item, Mapping)])
        reference_action = build_reference_action(step, target)
        human_action_repr = action_reprs[idx] if idx < len(action_reprs) else None
        steps.append(
            {
                "o_t": build_observation(step, include_raw_html=include_raw_html),
                "a_t": json.dumps(reference_action, ensure_ascii=False),
                "y_t": build_result(step, target),
                "r_t": 1.0,
                "reference_next_action": reference_action,
                "metadata": {
                    "dataset": "mind2web",
                    "split": split,
                    "annotation_id": annotation_id,
                    "website": website,
                    "domain": domain,
                    "subdomain": subdomain,
                    "action_uid": step.get("action_uid"),
                    "human_action_repr": human_action_repr,
                    "backend_node_id": target.get("backend_node_id"),
                    "operation": step.get("operation"),
                    "reference_source": "offline_gold_action",
                },
            }
        )
    return {
        "trajectory_id": annotation_id or f"mind2web_{split}",
        "task_type": website or domain or split,
        "dataset_name": "mind2web",
        "split": split,
        "website": website,
        "domain": domain,
        "subdomain": subdomain,
        "goal": goal,
        "task_goal": goal,
        "instruction": goal,
        "steps": steps,
        "success": True,
        "done": True,
        "metadata": {
            "num_steps": len(steps),
            "source": "Mind2Web offline human trajectory",
        },
    }


def iter_tasks(args: argparse.Namespace) -> Iterable[Dict[str, Any]]:
    root = args.mind2web_data
    count = 0
    skipped = 0
    for split in args.splits:
        for path in iter_split_files(root, split):
            for task in load_json_file(path):
                if skipped < args.start_index:
                    skipped += 1
                    continue
                converted = convert_task(task, split=split, include_raw_html=args.include_raw_html, max_steps_per_task=args.max_steps_per_task)
                yield converted
                count += 1
                if args.limit is not None and count >= args.limit:
                    return


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.output.open("w", encoding="utf-8") as f:
        for record in iter_tasks(args):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    summary = {
        "mind2web_data": str(args.mind2web_data),
        "splits": args.splits,
        "output": str(args.output),
        "tasks_written": written,
        "start_index": args.start_index,
        "limit": args.limit,
        "max_steps_per_task": args.max_steps_per_task,
        "include_raw_html": args.include_raw_html,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
