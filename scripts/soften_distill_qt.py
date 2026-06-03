#!/usr/bin/env python3
"""Apply first-order neighborhood softening to teacher q_T distributions.

Principles:
- Preserve top-1 teacher action as the semantic anchor.
- Add only first-order neighbors that differ by exactly one local axis change.
- Do not cross tau.
- Prefer local gamma/window/filter neighbors.

For one-hot teacher distributions:
- top-1 keeps (1 - soften_mass)
- soften_mass is distributed across valid first-order neighbors

For already-soft teacher distributions:
- keep support unchanged and apply light temperature smoothing on the existing support only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch

from agent_system.view_compiler.view_types import (
    ALL_VIEW_ACTIONS,
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewScope,
    view_action_to_dict,
)


def load_records(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, Mapping):
        raise ValueError(f"Expected mapping in {path}")
    if "distill_records" not in obj:
        raise ValueError(f"Expected 'distill_records' in {path}")
    return dict(obj), list(obj["distill_records"])


def save_records(template_obj: Dict[str, Any], records: List[Dict[str, Any]], output_path: Path) -> None:
    template_obj = dict(template_obj)
    template_obj["distill_records"] = records
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(template_obj, output_path)


def _granularity_neighbors(g: Granularity) -> List[Granularity]:
    if g == Granularity.COARSE:
        return [Granularity.MEDIUM]
    if g == Granularity.MEDIUM:
        return [Granularity.COARSE, Granularity.FINE]
    return [Granularity.MEDIUM]


def _window_neighbors(w: TimeWindow) -> List[TimeWindow]:
    if w == TimeWindow.K1:
        return [TimeWindow.K2]
    if w == TimeWindow.K2:
        return [TimeWindow.K1, TimeWindow.ALL]
    return [TimeWindow.K2]


def _filter_neighbors(f: OutcomeFilter) -> List[OutcomeFilter]:
    if f == OutcomeFilter.ALL:
        return [OutcomeFilter.STATE_UPDATE, OutcomeFilter.EXCEPTION]
    neighbors = [OutcomeFilter.ALL]
    if f == OutcomeFilter.NO_OBSERVED_CHANGE:
        return neighbors
    return neighbors


def first_order_neighbors(action: ViewAction) -> List[ViewAction]:
    out: List[ViewAction] = []

    for g2 in _granularity_neighbors(action.granularity):
        out.append(ViewAction(
            view_type=action.view_type,
            scope=ViewScope(
                time_window=action.scope.time_window,
                outcome_filter=action.scope.outcome_filter,
            ),
            granularity=g2,
        ))

    for w2 in _window_neighbors(action.scope.time_window):
        out.append(ViewAction(
            view_type=action.view_type,
            scope=ViewScope(
                time_window=w2,
                outcome_filter=action.scope.outcome_filter,
            ),
            granularity=action.granularity,
        ))

    for f2 in _filter_neighbors(action.scope.outcome_filter):
        out.append(ViewAction(
            view_type=action.view_type,
            scope=ViewScope(
                time_window=action.scope.time_window,
                outcome_filter=f2,
            ),
            granularity=action.granularity,
        ))

    dedup: Dict[int, ViewAction] = {}
    for a in out:
        if a.action_index != action.action_index:
            dedup[a.action_index] = a
    return list(dedup.values())


def support_from_q(q: torch.Tensor, eps: float = 1e-8) -> List[int]:
    return [int(i) for i in torch.nonzero(q > eps, as_tuple=False).view(-1).tolist()]


def temperature_smooth_support(q: torch.Tensor, temperature: float) -> torch.Tensor:
    support = support_from_q(q)
    if len(support) <= 1:
        return q.clone()
    probs = q[support].clamp_min(1e-8)
    logits = torch.log(probs) / max(temperature, 1e-6)
    smoothed = torch.softmax(logits, dim=-1)
    out = torch.zeros_like(q)
    out[support] = smoothed
    return out


def soften_onehot(top_idx: int, soften_mass: float) -> torch.Tensor:
    q = torch.zeros(len(ALL_VIEW_ACTIONS), dtype=torch.float32)
    top_action = ALL_VIEW_ACTIONS[top_idx]
    neighbors = first_order_neighbors(top_action)
    if not neighbors:
        q[top_idx] = 1.0
        return q

    q[top_idx] = 1.0 - soften_mass
    neighbor_mass = soften_mass / len(neighbors)
    for a in neighbors:
        q[a.action_index] += neighbor_mass
    return q / q.sum().clamp_min(1e-8)


def teacher_distribution_from_q(q: torch.Tensor, top_k: int = 8) -> List[Dict[str, Any]]:
    values, indices = torch.topk(q, k=min(top_k, int((q > 1e-8).sum().item()) or 1))
    out: List[Dict[str, Any]] = []
    for value, idx in zip(values.tolist(), indices.tolist()):
        if value <= 0:
            continue
        out.append({
            "a_view": view_action_to_dict(ALL_VIEW_ACTIONS[int(idx)]),
            "score": float(value),
            "rationale": "softened_first_order_neighbor" if len(out) > 0 else "teacher_top_after_softening",
        })
    return out


def process_records(
    records: Sequence[Dict[str, Any]],
    soften_mass: float,
    temperature: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    out: List[Dict[str, Any]] = []
    onehot_count = 0
    softened_count = 0
    support_sizes_before: List[int] = []
    support_sizes_after: List[int] = []

    for record in records:
        q = record.get("q_T")
        if q is None:
            out.append(dict(record))
            continue
        if not torch.is_tensor(q):
            q = torch.tensor(q, dtype=torch.float32)
        else:
            q = q.detach().cpu().to(dtype=torch.float32)

        if torch.isnan(q).any() or float(q.sum().item()) <= 0:
            out.append(dict(record))
            continue

        q = q / q.sum().clamp_min(1e-8)
        support_before = support_from_q(q)
        support_sizes_before.append(len(support_before))

        if len(support_before) == 1:
            onehot_count += 1
            top_idx = support_before[0]
            q_new = soften_onehot(top_idx, soften_mass=soften_mass)
            softened_count += 1
        else:
            q_new = temperature_smooth_support(q, temperature=temperature)

        q_new = q_new / q_new.sum().clamp_min(1e-8)
        support_sizes_after.append(len(support_from_q(q_new)))

        new_record = dict(record)
        new_record["q_T"] = q_new
        new_record["teacher_distribution"] = teacher_distribution_from_q(q_new, top_k=8)
        out.append(new_record)

    metrics = {
        "records": float(len(records)),
        "onehot_count": float(onehot_count),
        "softened_count": float(softened_count),
        "onehot_ratio": float(onehot_count / len(records)) if records else 0.0,
        "avg_support_before": float(sum(support_sizes_before) / max(len(support_sizes_before), 1)),
        "avg_support_after": float(sum(support_sizes_after) / max(len(support_sizes_after), 1)),
    }
    return out, metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Apply first-order neighborhood softening to distill q_T")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--soften-mass", type=float, default=0.10)
    p.add_argument("--temperature", type=float, default=1.3)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    template, records = load_records(args.input)
    softened, metrics = process_records(records, soften_mass=args.soften_mass, temperature=args.temperature)
    save_records(template, softened, args.output)
    print(json.dumps({
        "input": str(args.input),
        "output": str(args.output),
        "soften_mass": args.soften_mass,
        "temperature": args.temperature,
        **metrics,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
