#!/usr/bin/env python3
"""Render Mind2Web MemCompiler optical-view samples for visual inspection.

The script reads the Step A trajectory JSONL and the optional Step B distill
JSONL, compiles teacher-selected view actions into PNGs, and writes a small
HTML index plus machine-readable manifests.

Example:
  python scripts/render_mind2web_view_samples.py \
    --trajectory-path data/memcompiler/reference_policy_mind2web_325.jsonl \
    --distill-path logs/memcompiler/mind2web_distill_325.jsonl \
    --output-dir results/mind2web_render_samples \
    --limit 20 \
    --views-per-record 1
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from PIL import Image, ImageChops

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.event_stream.annotator import EventAnnotator  # noqa: E402
from agent_system.event_stream.event_stream import EventStream  # noqa: E402
from agent_system.event_stream.events import RawEvent  # noqa: E402
from agent_system.view_compiler.compiler import OpticCompiler  # noqa: E402
from agent_system.view_compiler.view_types import (  # noqa: E402
    ALL_VIEW_ACTIONS,
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewScope,
    ViewType,
    view_action_from_dict,
    view_action_to_dict,
)


DEFAULT_ACTIONS: List[ViewAction] = [
    ViewAction(
        view_type=ViewType.ACTION_EFFECT,
        scope=ViewScope(TimeWindow.K2, outcome_filter=OutcomeFilter.ALL),
        granularity=Granularity.MEDIUM,
    ),
    ViewAction(
        view_type=ViewType.TEMPORAL_TRACE,
        scope=ViewScope(TimeWindow.K2, outcome_filter=OutcomeFilter.ALL),
        granularity=Granularity.MEDIUM,
    ),
    ViewAction(
        view_type=ViewType.ENTITY_STATE,
        scope=ViewScope(TimeWindow.K2, outcome_filter=OutcomeFilter.STATE_UPDATE),
        granularity=Granularity.MEDIUM,
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render Mind2Web optical view PNG samples.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--trajectory-path",
        type=Path,
        default=Path("data/memcompiler/reference_policy_mind2web_325.jsonl"),
        help="Step A trajectory JSONL.",
    )
    parser.add_argument(
        "--distill-path",
        type=Path,
        default=Path("logs/memcompiler/mind2web_distill_325.jsonl"),
        help="Step B teacher/distill JSONL. If missing, fallback actions are rendered.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/mind2web_render_samples"),
        help="Directory for PNG, JSON, and HTML outputs.",
    )
    parser.add_argument("--limit", type=int, default=20, help="Number of decision points to render.")
    parser.add_argument("--start", type=int, default=0, help="Skip this many eligible decision points.")
    parser.add_argument(
        "--sample-mode",
        choices=["sequential", "random"],
        default="sequential",
        help="How to choose decision points after filtering.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when --sample-mode random is selected.",
    )
    parser.add_argument("--views-per-record", type=int, default=1, help="Teacher top-k views to render per decision point.")
    parser.add_argument("--min-history", type=int, default=1, help="Require at least this many prior events.")
    parser.add_argument("--max-obs-chars", type=int, default=4000, help="Truncate observations before annotation/render context.")
    parser.add_argument("--require-distill", action="store_true", help="Skip decision points without a matching distill record.")
    parser.add_argument("--render-all-view-types", action="store_true", help="Also render one default action for each view type.")
    parser.add_argument(
        "--render-unannotated-baseline",
        action="store_true",
        help="Also render the same view with no EventAnnotator to reproduce the old degraded path.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[WARN] JSONL parse failed at {path}:{line_idx}: {exc}", file=sys.stderr)
                continue
            if isinstance(item, dict):
                records.append(item)
    return records


def load_distill_lookup(path: Path) -> Dict[Tuple[str, int], Dict[str, Any]]:
    lookup: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if not path.exists():
        print(f"[WARN] distill file not found, using fallback view actions: {path}", file=sys.stderr)
        return lookup

    for record in load_jsonl(path):
        trajectory_id = record.get("trajectory_id")
        step_idx = record.get("step_idx")
        if trajectory_id is None or step_idx is None:
            sample_id = str(record.get("sample_id") or "")
            if ":" in sample_id:
                maybe_tid, maybe_step = sample_id.rsplit(":", 1)
                trajectory_id = trajectory_id or maybe_tid
                step_idx = step_idx if step_idx is not None else maybe_step
        try:
            key = (str(trajectory_id), int(step_idx))
        except (TypeError, ValueError):
            continue
        lookup[key] = record
    return lookup


def parse_maybe_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    if text[0] not in "[{":
        return value
    try:
        return json.loads(text)
    except Exception:
        return value


def compact_text(value: Any, max_chars: int = 600) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, default=str)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def action_label(action: Any) -> str:
    action = parse_maybe_json(action)
    if isinstance(action, Mapping):
        action_type = action.get("action_type") or action.get("op") or action.get("type") or "action"
        target = action.get("target") or action.get("element") or action.get("candidate") or ""
        value = action.get("value")
        parts = [str(action_type)]
        if target:
            parts.append(str(target))
        if value not in (None, ""):
            parts.append(f"value={value}")
        return compact_text(" ".join(parts), max_chars=220)
    return compact_text(action, max_chars=220)


def entity_hint(action: Any) -> str:
    action = parse_maybe_json(action)
    if isinstance(action, Mapping):
        target = action.get("target") or action.get("element") or action.get("candidate")
        if target not in (None, ""):
            return compact_text(target, max_chars=180)
    return action_label(action)


def action_metadata(action: Any) -> Dict[str, Any]:
    parsed = parse_maybe_json(action)
    if not isinstance(parsed, Mapping):
        return {}
    metadata: Dict[str, Any] = {}
    action_type = parsed.get("action_type") or parsed.get("op") or parsed.get("type")
    target = parsed.get("target") or parsed.get("element") or parsed.get("candidate")
    value = parsed.get("value")
    if action_type not in (None, ""):
        metadata["action_type"] = str(action_type).strip().lower()
    if target not in (None, ""):
        metadata["target"] = str(target).strip()
    if value not in (None, ""):
        metadata["value"] = str(value)
    return metadata


def event_result_label(result: Any) -> str:
    result = parse_maybe_json(result)
    if isinstance(result, Mapping):
        operation = result.get("executed_operation") or result.get("operation") or {}
        target = result.get("target") or {}
        parts = []
        if operation:
            parts.append(f"executed={compact_text(operation, max_chars=120)}")
        if isinstance(target, Mapping):
            node_id = target.get("backend_node_id")
            tag = target.get("tag")
            if tag or node_id:
                parts.append(f"target={tag or '?'}#{node_id or '?'}")
        if parts:
            return "; ".join(parts)
    return compact_text(result, max_chars=300)


def build_event_stream(
    steps: Sequence[Mapping[str, Any]],
    step_idx: int,
    *,
    annotate: bool,
    max_obs_chars: int,
) -> EventStream:
    stream = EventStream(batch_size=1)
    annotator = EventAnnotator() if annotate else None

    for i, step in enumerate(steps[:step_idx]):
        raw_action = step.get("a_t", step.get("reference_next_action", ""))
        raw_result = step.get("y_t", step.get("result", ""))
        raw_obs = step.get("o_t", step.get("observation", ""))
        action_meta = action_metadata(raw_action)

        if isinstance(raw_action, Mapping):
            raw_action_for_event = json.dumps(raw_action, ensure_ascii=False)
        else:
            raw_action_for_event = "" if raw_action is None else str(raw_action)

        raw_event = RawEvent(
            o_t=compact_text(raw_obs, max_chars=max_obs_chars),
            a_t=raw_action_for_event,
            y_t=event_result_label(raw_result),
            r_t=step.get("r_t", step.get("reward")),
            m_t={
                **action_meta,
                "timestamp": float(i),
                "step_idx": i,
                "action_label": action_label(raw_action),
                "entity_hint": entity_hint(raw_action),
                "dataset": "mind2web",
                "interaction_delta": True,
            },
        )
        stream.append(raw_event, annotator(raw_event) if annotator else None, env_idx=0)

    return stream


def default_actions_for_all_view_types() -> List[ViewAction]:
    return [
        ViewAction(vt, ViewScope(TimeWindow.K2, outcome_filter=OutcomeFilter.ALL), Granularity.MEDIUM)
        for vt in ViewType
    ]


def action_name(action: ViewAction) -> str:
    data = view_action_to_dict(action)
    return "{tau}_{window}_{filter}_{gamma}".format(**data)


def actions_from_distill(record: Optional[Mapping[str, Any]], k: int) -> List[ViewAction]:
    if not record:
        return DEFAULT_ACTIONS[:k]

    parsed: List[ViewAction] = []
    seen = set()

    def add_action(raw_action: Any) -> None:
        if isinstance(raw_action, Mapping) and isinstance(raw_action.get("a_view"), Mapping):
            raw_action = raw_action["a_view"]
        if not isinstance(raw_action, Mapping):
            return
        try:
            action = view_action_from_dict(raw_action)
        except Exception:
            return
        key = action.action_index
        if key in seen:
            return
        seen.add(key)
        parsed.append(action)

    for item in record.get("teacher_top_actions") or []:
        add_action(item)
        if len(parsed) >= k:
            return parsed[:k]

    teacher_distribution = record.get("teacher_distribution") or []
    if isinstance(teacher_distribution, list):
        ranked = sorted(
            [item for item in teacher_distribution if isinstance(item, Mapping)],
            key=lambda item: float(item.get("score", item.get("prob", 0.0)) or 0.0),
            reverse=True,
        )
        for item in ranked:
            add_action(item.get("a_view", item))
            if len(parsed) >= k:
                return parsed[:k]

    q_t = record.get("q_T")
    if isinstance(q_t, list) and len(q_t) == len(ALL_VIEW_ACTIONS):
        top_indices = sorted(range(len(q_t)), key=lambda idx: float(q_t[idx]), reverse=True)
        for idx in top_indices:
            action = ALL_VIEW_ACTIONS[idx]
            if action.action_index not in seen:
                seen.add(action.action_index)
                parsed.append(action)
            if len(parsed) >= k:
                return parsed[:k]

    for action in DEFAULT_ACTIONS:
        if action.action_index not in seen:
            parsed.append(action)
            seen.add(action.action_index)
        if len(parsed) >= k:
            break

    return parsed[:k]


def iter_decision_points(
    trajectories: Sequence[Mapping[str, Any]],
    distill_lookup: Mapping[Tuple[str, int], Mapping[str, Any]],
    *,
    start: int,
    limit: int,
    min_history: int,
    require_distill: bool,
) -> Iterable[Dict[str, Any]]:
    skipped = 0
    yielded = 0
    for traj in trajectories:
        trajectory_id = str(traj.get("trajectory_id") or traj.get("id") or "")
        goal = traj.get("goal") or traj.get("task_goal") or traj.get("instruction") or ""
        steps = traj.get("steps") or []
        if not isinstance(steps, list):
            continue
        for step_idx, step in enumerate(steps):
            if not isinstance(step, Mapping):
                continue
            if step_idx < min_history:
                continue
            distill_record = distill_lookup.get((trajectory_id, step_idx))
            if require_distill and distill_record is None:
                continue
            reference = step.get("reference_next_action", step.get("a_t"))
            if reference in (None, ""):
                continue
            if skipped < start:
                skipped += 1
                continue
            yield {
                "trajectory": traj,
                "trajectory_id": trajectory_id,
                "goal": goal,
                "steps": steps,
                "step": step,
                "step_idx": step_idx,
                "reference": reference,
                "distill_record": distill_record,
            }
            yielded += 1
            if yielded >= limit:
                return


def to_plain(value: Any) -> Any:
    if is_dataclass(value):
        return {key: to_plain(val) for key, val in asdict(value).items()}
    if isinstance(value, Enum):
        return value.name.lower()
    if isinstance(value, Mapping):
        return {str(key): to_plain(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    return value


def structured_summary(stream: EventStream) -> Dict[str, Any]:
    raw_events, structured_events = stream.get_env_stream(0)
    entity_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    outcome_counts: Counter[str] = Counter()
    delta_count = 0
    missing_structured = 0

    for structured in structured_events:
        if structured is None:
            missing_structured += 1
            continue
        entity_counts[str(structured.entity)] += 1
        action_counts[str(structured.act_type)] += 1
        outcome_counts[str(structured.outcome_type)] += 1
        delta_count += len(structured.delta_s)

    return {
        "event_count": len(raw_events),
        "structured_count": len(structured_events) - missing_structured,
        "missing_structured": missing_structured,
        "delta_count": delta_count,
        "top_entities": entity_counts.most_common(5),
        "action_types": action_counts.most_common(),
        "outcome_types": outcome_counts.most_common(),
    }


def image_diagnostics(image: Image.Image) -> Dict[str, Any]:
    rgb = image.convert("RGB")
    white = Image.new("RGB", rgb.size, (255, 255, 255))
    diff = ImageChops.difference(rgb, white)
    bbox = diff.getbbox()
    if bbox is None:
        coverage = 0.0
    else:
        coverage = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / float(rgb.width * rgb.height)
    return {
        "width": rgb.width,
        "height": rgb.height,
        "nonwhite_bbox": bbox,
        "nonwhite_bbox_coverage": round(coverage, 4),
        "looks_blank": coverage < 0.03,
    }


def safe_filename(text: str, max_len: int = 120) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    text = re.sub(r"_+", "_", text).strip("_")
    return (text or "sample")[:max_len]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def render_sample(
    compiler: OpticCompiler,
    decision: Mapping[str, Any],
    action: ViewAction,
    *,
    output_dir: Path,
    sample_idx: int,
    action_rank: int,
    annotate: bool,
    max_obs_chars: int,
) -> Dict[str, Any]:
    steps = decision["steps"]
    step_idx = int(decision["step_idx"])
    current_step = decision["step"]
    trajectory_id = str(decision["trajectory_id"])
    goal = decision.get("goal", "")

    stream = build_event_stream(
        steps,
        step_idx,
        annotate=annotate,
        max_obs_chars=max_obs_chars,
    )
    observation = compact_text(current_step.get("o_t", ""), max_chars=max_obs_chars)
    image, data = compiler.compile_with_data(
        stream=stream,
        view_action=action,
        env_idx=0,
        observation=observation,
        task_goal=compact_text(goal, max_chars=1000),
    )

    mode = "annotated" if annotate else "raw"
    stem = safe_filename(
        f"{sample_idx:03d}_step{step_idx:03d}_rank{action_rank}_{mode}_{action_name(action)}"
    )
    image_path = output_dir / f"{stem}.png"
    data_path = output_dir / f"{stem}.ir.json"
    stream_path = output_dir / f"{stem}.stream.json"

    image.save(image_path)
    intermediate = to_plain(data)
    write_json(data_path, intermediate)
    write_json(stream_path, structured_summary(stream))

    manifest = {
        "sample_index": sample_idx,
        "trajectory_id": trajectory_id,
        "step_idx": step_idx,
        "mode": mode,
        "rank": action_rank,
        "view_action": view_action_to_dict(action),
        "image_path": str(image_path),
        "data_path": str(data_path),
        "stream_path": str(stream_path),
        "image": image_diagnostics(image),
        "intermediate_summary": {
            "view_type": intermediate.get("view_type"),
            "entry_count": len(intermediate.get("entries") or []),
            "labels": intermediate.get("labels") or [],
            "summary": intermediate.get("summary") or {},
            "highlights": intermediate.get("highlights") or [],
        },
        "stream_summary": structured_summary(stream),
        "goal_preview": compact_text(goal, max_chars=240),
        "reference_action": parse_maybe_json(decision.get("reference")),
    }
    return manifest


def html_escape_json(value: Any, max_chars: int = 1200) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    if len(text) > max_chars:
        text = text[: max_chars - 3] + "..."
    return html.escape(text)


def write_html_index(output_dir: Path, manifests: Sequence[Mapping[str, Any]]) -> Path:
    index_path = output_dir / "index.html"
    cards: List[str] = []
    for item in manifests:
        image_rel = Path(str(item["image_path"])).name
        ir_rel = Path(str(item["data_path"])).name
        stream_rel = Path(str(item["stream_path"])).name
        action = item["view_action"]
        title = (
            f"{item['sample_index']:03d} "
            f"{item['trajectory_id']} step={item['step_idx']} "
            f"{action['tau']}/{action['window']}/{action['filter']}/{action['gamma']} "
            f"[{item['mode']}]"
        )
        cards.append(
            f"""
            <section class="card">
              <h2>{html.escape(title)}</h2>
              <a href="{html.escape(image_rel)}"><img src="{html.escape(image_rel)}" loading="lazy"></a>
              <p><strong>Goal:</strong> {html.escape(str(item.get("goal_preview", "")))}</p>
              <p><strong>Image:</strong> {html.escape(json.dumps(item.get("image", {}), ensure_ascii=False))}</p>
              <p><strong>IR:</strong> entries={item.get("intermediate_summary", {}).get("entry_count")} labels={html.escape(str(item.get("intermediate_summary", {}).get("labels", [])))}</p>
              <p><a href="{html.escape(ir_rel)}">intermediate JSON</a> | <a href="{html.escape(stream_rel)}">stream summary JSON</a></p>
              <details>
                <summary>Reference / stream / IR summary</summary>
                <pre>{html_escape_json({
                    "reference_action": item.get("reference_action"),
                    "stream_summary": item.get("stream_summary"),
                    "intermediate_summary": item.get("intermediate_summary"),
                })}</pre>
              </details>
            </section>
            """
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Mind2Web Optical View Samples</title>
  <style>
    body {{ margin: 24px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #222; background: #fafafa; }}
    h1 {{ margin: 0 0 16px; font-size: 24px; }}
    .meta {{ margin-bottom: 24px; color: #555; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; }}
    .card {{ background: white; border: 1px solid #ddd; border-radius: 8px; padding: 14px; }}
    .card h2 {{ font-size: 14px; margin: 0 0 10px; overflow-wrap: anywhere; }}
    .card img {{ width: 100%; height: auto; border: 1px solid #ddd; background: white; }}
    p {{ font-size: 13px; line-height: 1.4; }}
    pre {{ white-space: pre-wrap; overflow-wrap: anywhere; font-size: 12px; background: #f5f5f5; padding: 10px; }}
  </style>
</head>
<body>
  <h1>Mind2Web Optical View Samples</h1>
  <div class="meta">Rendered {len(manifests)} image(s). Open each PNG directly for full resolution.</div>
  <main class="grid">
    {''.join(cards)}
  </main>
</body>
</html>
"""
    index_path.write_text(html_doc, encoding="utf-8")
    return index_path


def main() -> int:
    args = parse_args()
    if not args.trajectory_path.exists():
        raise FileNotFoundError(f"Trajectory file not found: {args.trajectory_path}")
    if args.limit <= 0:
        raise ValueError("--limit must be > 0")
    if args.views_per_record <= 0:
        raise ValueError("--views-per-record must be > 0")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trajectories = load_jsonl(args.trajectory_path)
    distill_lookup = load_distill_lookup(args.distill_path)
    compiler = OpticCompiler()

    manifests: List[Dict[str, Any]] = []
    scan_limit = args.limit if args.sample_mode == "sequential" else 10**12
    decisions = list(
        iter_decision_points(
            trajectories,
            distill_lookup,
            start=args.start,
            limit=scan_limit,
            min_history=args.min_history,
            require_distill=args.require_distill,
        )
    )
    if not decisions:
        raise RuntimeError("No eligible decision points found. Try --min-history 0 or omit --require-distill.")
    if args.sample_mode == "random":
        import random
        rng = random.Random(args.seed)
        rng.shuffle(decisions)
        decisions = decisions[:args.limit]

    for sample_idx, decision in enumerate(decisions):
        distill_record = decision.get("distill_record")
        actions = actions_from_distill(distill_record, args.views_per_record)
        if args.render_all_view_types:
            seen = {action.action_index for action in actions}
            for action in default_actions_for_all_view_types():
                if action.action_index not in seen:
                    actions.append(action)
                    seen.add(action.action_index)

        for rank, action in enumerate(actions, start=1):
            manifests.append(
                render_sample(
                    compiler,
                    decision,
                    action,
                    output_dir=args.output_dir,
                    sample_idx=sample_idx,
                    action_rank=rank,
                    annotate=True,
                    max_obs_chars=args.max_obs_chars,
                )
            )
            if args.render_unannotated_baseline and rank == 1:
                manifests.append(
                    render_sample(
                        compiler,
                        decision,
                        action,
                        output_dir=args.output_dir,
                        sample_idx=sample_idx,
                        action_rank=rank,
                        annotate=False,
                        max_obs_chars=args.max_obs_chars,
                    )
                )

    manifest_json = args.output_dir / "manifest.json"
    manifest_jsonl = args.output_dir / "manifest.jsonl"
    write_json(manifest_json, manifests)
    with manifest_jsonl.open("w", encoding="utf-8") as f:
        for item in manifests:
            f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
    index_path = write_html_index(args.output_dir, manifests)

    summary = {
        "trajectory_path": str(args.trajectory_path),
        "distill_path": str(args.distill_path),
        "output_dir": str(args.output_dir),
        "decision_points": len(decisions),
        "images": len(manifests),
        "index_html": str(index_path),
        "manifest_json": str(manifest_json),
        "manifest_jsonl": str(manifest_jsonl),
        "blankish_images": sum(1 for item in manifests if item.get("image", {}).get("looks_blank")),
        "zero_entry_views": sum(
            1 for item in manifests
            if item.get("intermediate_summary", {}).get("entry_count", 0) == 0
        ),
        "delta_zero_views": sum(
            1 for item in manifests
            if item.get("stream_summary", {}).get("delta_count", 0) == 0
        ),
        "state_change_views_without_deltas": sum(
            1 for item in manifests
            if item.get("view_action", {}).get("filter") == "state_change"
            and item.get("stream_summary", {}).get("delta_count", 0) == 0
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
