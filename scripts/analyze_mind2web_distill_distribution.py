#!/usr/bin/env python3
"""Audit Mind2Web Step-B distill tau distributions before and after preprocess."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.view_compiler.view_types import (  # noqa: E402
    ALL_VIEW_ACTIONS,
    TAU_LABELS,
    view_action_from_dict,
)
from agent_system.view_planner.training.teacher import (  # noqa: E402
    normalize_teacher_distribution,
    teacher_distribution_to_dense,
)

NUM_ACTIONS = len(ALL_VIEW_ACTIONS)
TAU_BY_ACTION = [idx // 36 for idx in range(NUM_ACTIONS)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare raw Mind2Web teacher records against preprocessed planner "
            "records, focusing on tau soft mass, top-1 tau, dropped records, "
            "and action-cost bias."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--raw", type=Path, required=True, help="Raw Step-B distill .pt/.jsonl.")
    parser.add_argument(
        "--preprocessed",
        type=Path,
        required=True,
        help="Preprocessed planner distill .pt/.jsonl.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional machine-readable summary path.")
    parser.add_argument("--examples", type=int, default=8, help="Number of dropped/changed examples to print.")
    return parser.parse_args()


def _safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def load_records(path: Path) -> List[Mapping[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".jsonlines"}:
        records: List[Mapping[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    if isinstance(obj, Mapping):
                        records.append(obj)
        return records
    if suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
    else:
        obj = _safe_torch_load(path)

    if isinstance(obj, Mapping):
        for key in ("distill_records", "teacher_records", "records", "data"):
            value = obj.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, Mapping)]
        return [obj]
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, Mapping)]
    raise ValueError(f"Unsupported record container in {path}")


def record_key(record: Mapping[str, Any]) -> Tuple[str, Optional[int]]:
    tid = record.get("trajectory_id", record.get("traj_id"))
    step_idx = record.get("step_idx", record.get("t"))
    sample_id = record.get("sample_id", record.get("id"))

    if tid is not None and step_idx is not None:
        try:
            return str(tid), int(step_idx)
        except (TypeError, ValueError):
            return str(tid), None

    if sample_id is not None:
        text = str(sample_id)
        if ":" in text:
            maybe_tid, maybe_step = text.rsplit(":", 1)
            try:
                return maybe_tid, int(maybe_step)
            except ValueError:
                pass
        return text, None

    return f"anonymous_{id(record)}", None


def _as_float_list(value: Any) -> Optional[List[float]]:
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu().flatten().tolist()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        out: List[float] = []
        try:
            for item in value:
                out.append(float(item))
        except (TypeError, ValueError):
            return None
        return out
    return None


def coerce_q_t(record: Mapping[str, Any]) -> Tuple[Optional[torch.Tensor], Optional[str]]:
    q_value = record.get("q_T", record.get("teacher_q", record.get("q_t")))
    q_list = _as_float_list(q_value)
    if q_list is not None:
        if len(q_list) != NUM_ACTIONS:
            return None, f"bad_len:{len(q_list)}"
        q = torch.tensor(q_list, dtype=torch.float64)
    else:
        dist = record.get("teacher_distribution", record.get("teacher_dist"))
        if dist is None:
            return None, "missing"
        try:
            q = torch.tensor(
                teacher_distribution_to_dense(normalize_teacher_distribution(dist)),
                dtype=torch.float64,
            )
        except Exception as exc:  # pragma: no cover - defensive detail for audits
            return None, f"unparseable:{type(exc).__name__}"

    if q.numel() != NUM_ACTIONS:
        return None, f"bad_len:{q.numel()}"
    if not torch.isfinite(q).all():
        return None, "nan_or_inf"
    total = float(q.sum().item())
    if total <= 0.0:
        return None, "zero_sum"
    return q / total, None


def action_to_index(action: Any) -> Optional[int]:
    if action is None:
        return None
    if isinstance(action, int):
        return action if 0 <= action < NUM_ACTIONS else None
    if torch.is_tensor(action):
        return action_to_index(int(action.item()))
    if isinstance(action, Mapping):
        if "action_index" in action:
            return action_to_index(action["action_index"])
        if "index" in action:
            return action_to_index(action["index"])
        try:
            return int(view_action_from_dict(action).action_index)
        except (TypeError, ValueError):
            return None
    return None


def teacher_top_indices(record: Mapping[str, Any]) -> List[int]:
    top = record.get("teacher_top_actions", record.get("teacher_top_action"))
    raw_items: List[Any]
    if isinstance(top, list):
        raw_items = top
    elif top is not None:
        raw_items = [top]
    else:
        raw_items = []

    indices: List[int] = []
    for item in raw_items:
        idx = action_to_index(item)
        if idx is not None:
            indices.append(idx)

    if indices:
        return indices

    dist = record.get("teacher_distribution", record.get("teacher_dist"))
    if isinstance(dist, list):
        scored: List[Tuple[float, int]] = []
        for item in dist:
            if not isinstance(item, Mapping):
                continue
            idx = action_to_index(item.get("a_view", item.get("view_action", item)))
            if idx is None:
                continue
            try:
                score = float(item.get("score", item.get("probability", 0.0)) or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            scored.append((score, idx))
        return [idx for _, idx in sorted(scored, reverse=True)]

    return []


def tau_mass(q: torch.Tensor) -> torch.Tensor:
    return q.view(4, 36).sum(dim=1)


def tau_name(index: int) -> str:
    if 0 <= index < len(TAU_LABELS):
        return TAU_LABELS[index]
    return f"tau_{index}"


class DistributionAudit:
    def __init__(self) -> None:
        self.records = 0
        self.valid_q = 0
        self.invalid_reasons: Counter[str] = Counter()
        self.top_from_teacher = 0
        self.teacher_top_tau: Counter[int] = Counter()
        self.q_argmax_tau: Counter[int] = Counter()
        self.tau_marginal_argmax: Counter[int] = Counter()
        self.topk_presence_tau: Counter[int] = Counter()
        self.soft_mass = torch.zeros(4, dtype=torch.float64)
        self.cost_sum = torch.zeros(4, dtype=torch.float64)
        self.cost_count = torch.zeros(4, dtype=torch.float64)
        self.q_sums: List[float] = []

    def add(self, record: Mapping[str, Any]) -> None:
        self.records += 1
        q, reason = coerce_q_t(record)
        if q is None:
            self.invalid_reasons[reason or "unknown"] += 1
            return

        self.valid_q += 1
        self.q_sums.append(float(q.sum().item()))
        mass = tau_mass(q)
        self.soft_mass += mass
        self.q_argmax_tau[int(TAU_BY_ACTION[int(q.argmax().item())])] += 1
        self.tau_marginal_argmax[int(mass.argmax().item())] += 1

        top_indices = teacher_top_indices(record)
        if top_indices:
            self.top_from_teacher += 1
            self.teacher_top_tau[int(TAU_BY_ACTION[top_indices[0]])] += 1
            for tau_idx in sorted({int(TAU_BY_ACTION[idx]) for idx in top_indices}):
                self.topk_presence_tau[tau_idx] += 1

        costs = _as_float_list(record.get("action_costs"))
        if costs is not None and len(costs) == NUM_ACTIONS:
            tensor = torch.tensor(costs, dtype=torch.float64).view(4, 36)
            self.cost_sum += tensor.sum(dim=1)
            self.cost_count += torch.full((4,), 36.0, dtype=torch.float64)

    def to_dict(self) -> Dict[str, Any]:
        denom = max(self.valid_q, 1)
        cost_mean = []
        for i in range(4):
            count = float(self.cost_count[i].item())
            cost_mean.append(float(self.cost_sum[i].item() / count) if count else None)
        return {
            "records": self.records,
            "valid_q": self.valid_q,
            "invalid_q": dict(self.invalid_reasons),
            "q_sum_min": min(self.q_sums) if self.q_sums else None,
            "q_sum_max": max(self.q_sums) if self.q_sums else None,
            "teacher_top_records": self.top_from_teacher,
            "teacher_top_tau": counter_to_named_dict(self.teacher_top_tau, self.top_from_teacher),
            "q_argmax_tau": counter_to_named_dict(self.q_argmax_tau, self.valid_q),
            "tau_marginal_argmax": counter_to_named_dict(self.tau_marginal_argmax, self.valid_q),
            "topk_presence_tau": counter_to_named_dict(self.topk_presence_tau, self.top_from_teacher),
            "soft_mass_tau": {
                tau_name(i): {
                    "mass": float(self.soft_mass[i].item()),
                    "pct": float(self.soft_mass[i].item() / denom),
                }
                for i in range(4)
            },
            "mean_action_cost_tau": {tau_name(i): cost_mean[i] for i in range(4)},
        }


def counter_to_named_dict(counter: Counter[int], denom: int) -> Dict[str, Dict[str, float]]:
    safe_denom = max(int(denom), 1)
    return {
        tau_name(i): {
            "count": int(counter.get(i, 0)),
            "pct": float(counter.get(i, 0) / safe_denom),
        }
        for i in range(4)
    }


def audit_records(records: Sequence[Mapping[str, Any]]) -> DistributionAudit:
    audit = DistributionAudit()
    for record in records:
        audit.add(record)
    return audit


def key_map(records: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, Optional[int]], Mapping[str, Any]]:
    out: Dict[Tuple[str, Optional[int]], Mapping[str, Any]] = {}
    for record in records:
        out.setdefault(record_key(record), record)
    return out


def subset_by_keys(
    records_by_key: Mapping[Tuple[str, Optional[int]], Mapping[str, Any]],
    keys: Iterable[Tuple[str, Optional[int]]],
) -> List[Mapping[str, Any]]:
    return [records_by_key[key] for key in keys if key in records_by_key]


def compare_q_t(
    raw_by_key: Mapping[Tuple[str, Optional[int]], Mapping[str, Any]],
    pre_by_key: Mapping[Tuple[str, Optional[int]], Mapping[str, Any]],
    max_examples: int,
) -> Dict[str, Any]:
    matched_keys = sorted(set(raw_by_key) & set(pre_by_key), key=lambda x: (x[0], -1 if x[1] is None else x[1]))
    l1_values: List[float] = []
    tau_l1_values: List[float] = []
    q_argmax_tau_changed = 0
    tau_marginal_argmax_changed = 0
    changed_examples: List[Dict[str, Any]] = []

    for key in matched_keys:
        raw_q, _ = coerce_q_t(raw_by_key[key])
        pre_q, _ = coerce_q_t(pre_by_key[key])
        if raw_q is None or pre_q is None:
            continue
        l1 = float(torch.abs(raw_q - pre_q).sum().item())
        tau_l1 = float(torch.abs(tau_mass(raw_q) - tau_mass(pre_q)).sum().item())
        l1_values.append(l1)
        tau_l1_values.append(tau_l1)

        raw_top_tau = int(TAU_BY_ACTION[int(raw_q.argmax().item())])
        pre_top_tau = int(TAU_BY_ACTION[int(pre_q.argmax().item())])
        raw_marg_tau = int(tau_mass(raw_q).argmax().item())
        pre_marg_tau = int(tau_mass(pre_q).argmax().item())
        changed = raw_top_tau != pre_top_tau or raw_marg_tau != pre_marg_tau or l1 > 1e-6
        if raw_top_tau != pre_top_tau:
            q_argmax_tau_changed += 1
        if raw_marg_tau != pre_marg_tau:
            tau_marginal_argmax_changed += 1
        if changed and len(changed_examples) < max_examples:
            changed_examples.append(
                {
                    "key": key,
                    "q_l1": l1,
                    "tau_l1": tau_l1,
                    "raw_q_argmax_tau": tau_name(raw_top_tau),
                    "pre_q_argmax_tau": tau_name(pre_top_tau),
                    "raw_tau_marginal_argmax": tau_name(raw_marg_tau),
                    "pre_tau_marginal_argmax": tau_name(pre_marg_tau),
                }
            )

    compared = len(l1_values)
    return {
        "matched_keys": len(matched_keys),
        "compared_q": compared,
        "mean_q_l1": float(sum(l1_values) / compared) if compared else None,
        "max_q_l1": float(max(l1_values)) if l1_values else None,
        "mean_tau_l1": float(sum(tau_l1_values) / compared) if compared else None,
        "max_tau_l1": float(max(tau_l1_values)) if tau_l1_values else None,
        "q_argmax_tau_changed": q_argmax_tau_changed,
        "tau_marginal_argmax_changed": tau_marginal_argmax_changed,
        "examples": changed_examples,
    }


def fmt_pct(value: float) -> str:
    return f"{100.0 * value:7.3f}%"


def print_named_counts(title: str, data: Mapping[str, Mapping[str, float]]) -> None:
    print(f"\n{title}:")
    for name in TAU_LABELS:
        item = data.get(name, {"count": 0, "pct": 0.0})
        print(f"  {name:<18} {int(item.get('count', 0)):>7} {fmt_pct(float(item.get('pct', 0.0)))}")


def print_soft_mass(title: str, data: Mapping[str, Mapping[str, float]]) -> None:
    print(f"\n{title}:")
    for name in TAU_LABELS:
        item = data.get(name, {"mass": 0.0, "pct": 0.0})
        print(f"  {name:<18} {float(item.get('mass', 0.0)):>9.3f} {fmt_pct(float(item.get('pct', 0.0)))}")


def print_costs(data: Mapping[str, Optional[float]]) -> None:
    print("\nMean action_cost by tau:")
    for name in TAU_LABELS:
        value = data.get(name)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            text = "n/a"
        else:
            text = f"{float(value):.6f}"
        print(f"  {name:<18} {text:>10}")


def print_audit(name: str, audit: Mapping[str, Any]) -> None:
    print(f"\n[{name}]")
    print(f"records={audit['records']} valid_q={audit['valid_q']} teacher_top_records={audit['teacher_top_records']}")
    if audit["invalid_q"]:
        print(f"invalid_q={audit['invalid_q']}")
    if audit["q_sum_min"] is not None:
        print(f"q_sum_range=[{audit['q_sum_min']:.6f}, {audit['q_sum_max']:.6f}]")
    print_named_counts("Teacher top-1 tau", audit["teacher_top_tau"])
    print_named_counts("q_T joint argmax tau", audit["q_argmax_tau"])
    print_named_counts("q_T tau-marginal argmax", audit["tau_marginal_argmax"])
    print_named_counts("Top-k presence tau", audit["topk_presence_tau"])
    print_soft_mass("Soft score mass by tau", audit["soft_mass_tau"])
    print_costs(audit["mean_action_cost_tau"])


def build_report(raw_records: Sequence[Mapping[str, Any]], pre_records: Sequence[Mapping[str, Any]], examples: int) -> Dict[str, Any]:
    raw_by_key = key_map(raw_records)
    pre_by_key = key_map(pre_records)
    raw_keys = set(raw_by_key)
    pre_keys = set(pre_by_key)
    matched = raw_keys & pre_keys
    dropped = raw_keys - pre_keys
    extra = pre_keys - raw_keys

    dropped_records = subset_by_keys(raw_by_key, dropped)
    kept_raw_records = subset_by_keys(raw_by_key, matched)

    report = {
        "raw": audit_records(raw_records).to_dict(),
        "preprocessed": audit_records(pre_records).to_dict(),
        "raw_kept_subset": audit_records(kept_raw_records).to_dict(),
        "raw_dropped_subset": audit_records(dropped_records).to_dict(),
        "matching": {
            "raw_unique_keys": len(raw_keys),
            "preprocessed_unique_keys": len(pre_keys),
            "matched_keys": len(matched),
            "dropped_raw_keys": len(dropped),
            "extra_preprocessed_keys": len(extra),
            "dropped_examples": [
                {"key": key, "teacher_top_tau": first_teacher_tau(raw_by_key[key])}
                for key in sorted(dropped, key=lambda x: (x[0], -1 if x[1] is None else x[1]))[:examples]
            ],
            "extra_examples": [
                {"key": key, "teacher_top_tau": first_teacher_tau(pre_by_key[key])}
                for key in sorted(extra, key=lambda x: (x[0], -1 if x[1] is None else x[1]))[:examples]
            ],
        },
        "q_t_comparison": compare_q_t(raw_by_key, pre_by_key, examples),
    }
    return report


def first_teacher_tau(record: Mapping[str, Any]) -> Optional[str]:
    top = teacher_top_indices(record)
    if top:
        return tau_name(int(TAU_BY_ACTION[top[0]]))
    q, _ = coerce_q_t(record)
    if q is not None:
        return tau_name(int(TAU_BY_ACTION[int(q.argmax().item())]))
    return None


def print_report(report: Mapping[str, Any]) -> None:
    matching = report["matching"]
    print("\n=== Key matching ===")
    print(f"raw_unique_keys={matching['raw_unique_keys']}")
    print(f"preprocessed_unique_keys={matching['preprocessed_unique_keys']}")
    print(f"matched_keys={matching['matched_keys']}")
    print(f"dropped_raw_keys={matching['dropped_raw_keys']}")
    print(f"extra_preprocessed_keys={matching['extra_preprocessed_keys']}")
    if matching["dropped_examples"]:
        print("dropped_examples:")
        for item in matching["dropped_examples"]:
            print(f"  {item['key']} top_tau={item['teacher_top_tau']}")
    if matching["extra_examples"]:
        print("extra_examples:")
        for item in matching["extra_examples"]:
            print(f"  {item['key']} top_tau={item['teacher_top_tau']}")

    print_audit("raw all", report["raw"])
    print_audit("preprocessed all", report["preprocessed"])
    if matching["dropped_raw_keys"]:
        print_audit("raw kept subset", report["raw_kept_subset"])
        print_audit("raw dropped subset", report["raw_dropped_subset"])

    comp = report["q_t_comparison"]
    print("\n=== q_T raw vs preprocessed on matched keys ===")
    print(f"matched_keys={comp['matched_keys']} compared_q={comp['compared_q']}")
    print(f"mean_q_l1={comp['mean_q_l1']}")
    print(f"max_q_l1={comp['max_q_l1']}")
    print(f"mean_tau_l1={comp['mean_tau_l1']}")
    print(f"max_tau_l1={comp['max_tau_l1']}")
    print(f"q_argmax_tau_changed={comp['q_argmax_tau_changed']}")
    print(f"tau_marginal_argmax_changed={comp['tau_marginal_argmax_changed']}")
    if comp["examples"]:
        print("changed_examples:")
        for item in comp["examples"]:
            print(
                "  {key} q_l1={q_l1:.6g} tau_l1={tau_l1:.6g} "
                "joint={raw_q_argmax_tau}->{pre_q_argmax_tau} "
                "marginal={raw_tau_marginal_argmax}->{pre_tau_marginal_argmax}".format(**item)
            )


def main() -> int:
    args = parse_args()
    raw_records = load_records(args.raw)
    pre_records = load_records(args.preprocessed)
    print(f"loaded raw={len(raw_records)} from {args.raw}")
    print(f"loaded preprocessed={len(pre_records)} from {args.preprocessed}")

    report = build_report(raw_records, pre_records, examples=max(args.examples, 0))
    print_report(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\njson_out={args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
