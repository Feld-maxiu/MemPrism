#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.event_stream.mind2web_observation_summary import (
    diff_mind2web_summaries,
    summarize_mind2web_observation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize Mind2Web candidate-window observations and show summary deltas.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True, help="Distill/debug JSONL with kept observation text.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSONL for summaries and deltas.")
    parser.add_argument("--start-index", type=int, default=0, help="First JSONL record to inspect.")
    parser.add_argument("--limit", type=int, default=1, help="Number of JSONL records to inspect.")
    parser.add_argument("--max-text-chars", type=int, default=320, help="Max focal text characters per summary.")
    return parser.parse_args()


def iter_records(path: Path, start_index: int, limit: int) -> Iterable[Dict[str, Any]]:
    seen = 0
    yielded = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            if seen < start_index:
                seen += 1
                continue
            if yielded >= limit:
                break
            seen += 1
            yielded += 1
            yield json.loads(line)


def observation_sequence(record: Mapping[str, Any]) -> List[Dict[str, Any]]:
    sequence: List[Dict[str, Any]] = []
    payload = record.get("teacher_input_payload") or {}
    for idx, event in enumerate(payload.get("prior_events") or []):
        if not isinstance(event, Mapping):
            continue
        sequence.append(
            {
                "label": f"prior_{idx}",
                "step_idx": event.get("step_idx", idx),
                "action": event.get("a_t") or event.get("expert_action") or event.get("expert_action_repr"),
                "outcome": event.get("y_t"),
                "observation": event.get("o_t"),
            }
        )
    sequence.append(
        {
            "label": "current",
            "step_idx": record.get("step_idx"),
            "action": record.get("reference_next_action") or payload.get("reference_next_action"),
            "outcome": None,
            "observation": record.get("observation") or payload.get("observation"),
        }
    )
    return sequence


def summarize_record(record: Mapping[str, Any], max_text_chars: int) -> Dict[str, Any]:
    summaries: List[Dict[str, Any]] = []
    sequence = observation_sequence(record)
    for item in sequence:
        summary = summarize_mind2web_observation(item.get("observation"), max_text_chars=max_text_chars)
        summaries.append(
            {
                "label": item.get("label"),
                "step_idx": item.get("step_idx"),
                "action": item.get("action"),
                "outcome": item.get("outcome"),
                "summary": summary,
            }
        )

    deltas = []
    for idx in range(1, len(summaries)):
        deltas.append(
            {
                "from": summaries[idx - 1]["label"],
                "to": summaries[idx]["label"],
                "delta": diff_mind2web_summaries(summaries[idx - 1]["summary"], summaries[idx]["summary"]),
            }
        )

    return {
        "sample_id": record.get("sample_id"),
        "trajectory_id": record.get("trajectory_id"),
        "step_idx": record.get("step_idx"),
        "summaries": summaries,
        "deltas": deltas,
    }


def print_report(result: Mapping[str, Any]) -> None:
    print(f"sample_id: {result.get('sample_id')}")
    print(f"trajectory_id: {result.get('trajectory_id')} step_idx: {result.get('step_idx')}")
    for item in result.get("summaries") or []:
        summary = item["summary"]
        print(f"\n[{item['label']}] action={item.get('action')}")
        print(
            "  state={state} focus={focus!r} kind={kind} topic={topic!r} active_nav={nav!r}".format(
                state=summary.get("surface_state"),
                focus=summary.get("focus_label"),
                kind=summary.get("focus_kind"),
                topic=summary.get("page_topic"),
                nav=summary.get("active_nav"),
            )
        )
        print(f"  ctas={summary.get('visible_ctas')}")
        print(f"  global_nav={summary.get('global_nav_items')}")
        print(f"  flags={summary.get('state_flags')}")
        print(f"  anchors={summary.get('anchors')}")
        print(f"  focal_text={summary.get('focal_text')}")
    for item in result.get("deltas") or []:
        delta = item["delta"]
        print(f"\n[delta {item['from']} -> {item['to']}] changed={delta.get('changed_keys')}")
        for key, value in (delta.get("updates") or {}).items():
            print(f"  {key}: {value.get('old')!r} -> {value.get('new')!r}")


def main() -> int:
    args = parse_args()
    results = [summarize_record(record, max_text_chars=args.max_text_chars) for record in iter_records(args.input, args.start_index, args.limit)]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
    for result in results:
        print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
