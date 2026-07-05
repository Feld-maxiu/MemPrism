#!/usr/bin/env python3
"""Build a tau-balanced distillation dataset for planner calibration.

Each input record is assigned a teacher tau by summing q_T over the 36
sigma/gamma actions for each view type and taking the marginal argmax.
The output keeps the original soft q_T labels unchanged; only the sampled
record set is balanced.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


NUM_TAU = 4
ACTIONS_PER_TAU = 36
NUM_ACTIONS = NUM_TAU * ACTIONS_PER_TAU


def _q_to_list(q_t: Any) -> List[float]:
    if q_t is None:
        raise ValueError("record is missing q_T")
    if hasattr(q_t, "detach") and hasattr(q_t, "cpu"):
        q_t = q_t.detach().cpu().tolist()
    elif hasattr(q_t, "tolist"):
        q_t = q_t.tolist()
    values = list(q_t)
    if len(values) != NUM_ACTIONS:
        raise ValueError(f"q_T must have {NUM_ACTIONS} entries, got {len(values)}")
    return [float(x) for x in values]


def teacher_tau_from_q(q_t: Any) -> int:
    values = _q_to_list(q_t)
    masses = [
        sum(values[tau * ACTIONS_PER_TAU:(tau + 1) * ACTIONS_PER_TAU])
        for tau in range(NUM_TAU)
    ]
    return max(range(NUM_TAU), key=lambda idx: (masses[idx], -idx))


def _parse_tau_indices(raw: str) -> List[int]:
    out: List[int] = []
    for part in str(raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value < 0 or value >= NUM_TAU:
            raise ValueError(f"tau index out of range: {value}")
        out.append(value)
    if not out:
        raise ValueError("at least one tau index is required")
    return sorted(dict.fromkeys(out))


def bucket_records_by_tau(
    records: Sequence[Mapping[str, Any]],
    *,
    tau_indices: Sequence[int] = tuple(range(NUM_TAU)),
) -> Dict[int, List[Dict[str, Any]]]:
    selected = set(int(x) for x in tau_indices)
    buckets: Dict[int, List[Dict[str, Any]]] = {int(tau): [] for tau in tau_indices}
    for record in records:
        tau = teacher_tau_from_q(record.get("q_T"))
        if tau not in selected:
            continue
        item = dict(record)
        item["teacher_tau"] = tau
        buckets[tau].append(item)
    return buckets


def _source_counts(buckets: Mapping[int, Sequence[Any]]) -> Dict[str, int]:
    return {str(tau): int(len(buckets.get(tau, []))) for tau in sorted(buckets)}


def balance_records_by_tau(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 7,
    tau_indices: Sequence[int] = tuple(range(NUM_TAU)),
    samples_per_tau: Optional[int] = None,
    with_replacement: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(int(seed))
    tau_indices = [int(x) for x in tau_indices]
    buckets = bucket_records_by_tau(records, tau_indices=tau_indices)
    source_counts = _source_counts(buckets)
    empty = [tau for tau, items in buckets.items() if not items]
    if empty:
        raise ValueError(f"cannot balance empty tau bucket(s): {empty}; source_counts={source_counts}")

    if samples_per_tau is None:
        target = min(len(items) for items in buckets.values())
    else:
        target = int(samples_per_tau)
        if target <= 0:
            raise ValueError("--samples-per-tau must be positive")

    balanced: List[Dict[str, Any]] = []
    for tau in tau_indices:
        items = list(buckets[tau])
        if target > len(items) and not with_replacement:
            raise ValueError(
                f"tau {tau} has only {len(items)} records, cannot sample {target} without replacement"
            )
        if with_replacement and target > len(items):
            chosen = [rng.choice(items) for _ in range(target)]
        else:
            chosen = rng.sample(items, target)
        balanced.extend(dict(item) for item in chosen)

    rng.shuffle(balanced)
    output_counts: Dict[str, int] = defaultdict(int)
    for item in balanced:
        output_counts[str(item["teacher_tau"])] += 1

    metrics = {
        "input_records": int(len(records)),
        "output_records": int(len(balanced)),
        "tau_indices": [int(x) for x in tau_indices],
        "samples_per_tau": int(target),
        "with_replacement": bool(with_replacement),
        "source_counts": source_counts,
        "output_counts": {str(k): int(output_counts[str(k)]) for k in tau_indices},
        "assignment": "argmax_tau_marginal_from_q_T",
        "seed": int(seed),
    }
    return balanced, metrics


def load_distill(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    import torch

    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(obj, Mapping):
        raise ValueError(f"expected mapping checkpoint at {path}")
    records = obj.get("distill_records", obj.get("records"))
    if records is None:
        raise ValueError(f"expected distill_records in {path}")
    return dict(obj), [dict(record) for record in records]


def save_distill(template: Mapping[str, Any], records: Sequence[Mapping[str, Any]], path: Path, metrics: Mapping[str, Any]) -> None:
    import torch

    obj = dict(template)
    obj["distill_records"] = [dict(record) for record in records]
    metadata = dict(obj.get("metadata", {}) or {})
    metadata["tau_balancing"] = dict(metrics)
    obj["metadata"] = metadata
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, str(path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a tau-balanced distill .pt for planner calibration.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tau-indices", default="0,1,2,3")
    parser.add_argument("--samples-per-tau", type=int, default=None)
    parser.add_argument("--with-replacement", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print metrics without writing output.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tau_indices = _parse_tau_indices(args.tau_indices)
    template, records = load_distill(args.input)
    balanced, metrics = balance_records_by_tau(
        records,
        seed=args.seed,
        tau_indices=tau_indices,
        samples_per_tau=args.samples_per_tau,
        with_replacement=args.with_replacement,
    )
    metrics.update({
        "input": str(args.input),
        "output": str(args.output),
        "dry_run": bool(args.dry_run),
    })
    if not args.dry_run:
        save_distill(template, balanced, args.output, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
