#!/usr/bin/env python3
"""Diagnose MemCompiler D1 teacher labels and an optional planner checkpoint.

The script answers two common questions:

1. Did the view teacher itself collapse to a small set of actions?
2. Did the trained planner collapse beyond the teacher distribution?
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.view_compiler.view_types import (  # noqa: E402
    ALL_VIEW_ACTIONS,
    view_action_to_dict,
)
from scripts.train_memcompiler_view_planner import (  # noqa: E402
    DistillationRecordDataset,
    ViewPolicyModel,
    action_index_to_axes,
    dense_teacher_distribution,
    load_checkpoint,
    load_records,
    load_torch,
    record_get,
    teacher_top_index,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose MemCompiler view-teacher distillation data and optional D1 checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--distill-data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--trajectory-jsonl", type=Path, default=None, help="Optional trajectory file for task_type grouping.")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--feature-mode", choices=["auto", "encoder", "z"], default="auto")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")

    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--d-feedforward", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    return parser.parse_args()


def pct(count: int, total: int) -> float:
    return float(count) / float(total) if total else 0.0


def safe_float(value: Any) -> float:
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(value)


def action_dict(index: int) -> Dict[str, Any]:
    return view_action_to_dict(ALL_VIEW_ACTIONS[int(index)])


def action_name(index: int) -> str:
    action = action_dict(index)
    return (
        f"{action['tau']}/"
        f"{action['window']}/"
        f"{action['filter']}/"
        f"{action['gamma']}"
    )


def axis_labels(index: int) -> Dict[str, str]:
    action = action_dict(index)
    return {
        "tau": str(action["tau"]),
        "sigma": f"{action['window']}|{action['filter']}",
        "window": str(action["window"]),
        "filter": str(action["filter"]),
        "gamma": str(action["gamma"]),
    }


def top_counter(counter: Counter, total: int, n: int) -> List[Dict[str, Any]]:
    return [
        {"name": str(name), "count": int(count), "pct": pct(int(count), total)}
        for name, count in counter.most_common(n)
    ]


def describe_values(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {}
    tensor = torch.tensor(values, dtype=torch.float32)
    quantiles = torch.quantile(tensor, torch.tensor([0.25, 0.5, 0.75]))
    return {
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "min": float(tensor.min().item()),
        "p25": float(quantiles[0].item()),
        "median": float(quantiles[1].item()),
        "p75": float(quantiles[2].item()),
        "max": float(tensor.max().item()),
    }


def load_task_type_by_trajectory(path: Optional[Path]) -> Dict[str, str]:
    if path is None or not path.exists():
        return {}
    mapping: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            trajectory_id = record.get("trajectory_id")
            task_type = record.get("task_type")
            if trajectory_id and task_type:
                mapping[str(trajectory_id)] = str(task_type)
    return mapping


def infer_task_type(record: Any, task_by_traj: Mapping[str, str]) -> str:
    task_type = record_get(record, "task_type")
    if task_type:
        return str(task_type)
    trajectory_id = record_get(record, "trajectory_id")
    if trajectory_id is not None and str(trajectory_id) in task_by_traj:
        return task_by_traj[str(trajectory_id)]
    sample_id = record_get(record, "sample_id")
    if isinstance(sample_id, str) and ":" in sample_id:
        return task_by_traj.get(sample_id.split(":", 1)[0], "unknown")
    return "unknown"


def add_counter(counter: Counter, name: str) -> None:
    counter[str(name)] += 1


def summarize_teacher(records: Sequence[Any], task_by_traj: Mapping[str, str], top_n: int) -> Dict[str, Any]:
    total = len(records)
    top_action_counts: Counter = Counter()
    tau_counts: Counter = Counter()
    sigma_counts: Counter = Counter()
    window_counts: Counter = Counter()
    filter_counts: Counter = Counter()
    gamma_counts: Counter = Counter()
    task_counts: Counter = Counter()
    task_axis_counts: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))

    soft_tau_mass: Counter = Counter()
    soft_sigma_mass: Counter = Counter()
    soft_gamma_mass: Counter = Counter()
    entropies: List[float] = []
    normalized_entropies: List[float] = []
    top1_probs: List[float] = []
    expected_costs: List[float] = []

    for record in records:
        q = dense_teacher_distribution(record)
        top_idx = teacher_top_index(record, q)
        labels = axis_labels(top_idx)
        task_type = infer_task_type(record, task_by_traj)

        add_counter(top_action_counts, action_name(top_idx))
        for key, counter in (
            ("tau", tau_counts),
            ("sigma", sigma_counts),
            ("window", window_counts),
            ("filter", filter_counts),
            ("gamma", gamma_counts),
        ):
            add_counter(counter, labels[key])
            task_axis_counts[task_type][key][labels[key]] += 1
        task_counts[task_type] += 1

        q_safe = q.clamp_min(1e-12)
        entropy = float(-(q_safe * q_safe.log()).sum().item())
        entropies.append(entropy)
        normalized_entropies.append(entropy / math.log(len(ALL_VIEW_ACTIONS)))
        top1_probs.append(float(q.max().item()))

        action_costs = record_get(record, "action_costs")
        if action_costs is not None:
            costs = torch.as_tensor(action_costs, dtype=torch.float32)
            if costs.numel() == len(ALL_VIEW_ACTIONS):
                expected_costs.append(float((q * costs).sum().item()))

        for action_idx, mass in enumerate(q.tolist()):
            if mass <= 0:
                continue
            soft_labels = axis_labels(action_idx)
            soft_tau_mass[soft_labels["tau"]] += float(mass)
            soft_sigma_mass[soft_labels["sigma"]] += float(mass)
            soft_gamma_mass[soft_labels["gamma"]] += float(mass)

    task_breakdown: Dict[str, Any] = {}
    for task_type, count in task_counts.items():
        task_breakdown[task_type] = {
            "count": int(count),
            "teacher_top_tau": top_counter(task_axis_counts[task_type]["tau"], int(count), top_n),
            "teacher_top_sigma": top_counter(task_axis_counts[task_type]["sigma"], int(count), top_n),
            "teacher_top_gamma": top_counter(task_axis_counts[task_type]["gamma"], int(count), top_n),
        }

    soft_total = float(total) if total else 1.0
    return {
        "num_records": total,
        "teacher_top_actions": top_counter(top_action_counts, total, top_n),
        "teacher_top_tau": top_counter(tau_counts, total, top_n),
        "teacher_top_sigma": top_counter(sigma_counts, total, top_n),
        "teacher_top_window": top_counter(window_counts, total, top_n),
        "teacher_top_filter": top_counter(filter_counts, total, top_n),
        "teacher_top_gamma": top_counter(gamma_counts, total, top_n),
        "teacher_soft_tau_mass": {key: float(value) / soft_total for key, value in soft_tau_mass.items()},
        "teacher_soft_sigma_mass": {key: float(value) / soft_total for key, value in soft_sigma_mass.items()},
        "teacher_soft_gamma_mass": {key: float(value) / soft_total for key, value in soft_gamma_mass.items()},
        "teacher_entropy": describe_values(entropies),
        "teacher_normalized_entropy": describe_values(normalized_entropies),
        "teacher_top1_probability": describe_values(top1_probs),
        "teacher_expected_cost": describe_values(expected_costs),
        "task_breakdown": task_breakdown,
    }


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def amp_context(device: torch.device, amp: str):
    if amp == "none" or device.type != "cuda":
        return torch.no_grad()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def checkpoint_config(path: Path) -> Mapping[str, Any]:
    obj = load_torch(path)
    if isinstance(obj, Mapping):
        config = obj.get("config")
        if isinstance(config, Mapping):
            return config
    return {}


def config_value(args: argparse.Namespace, config: Mapping[str, Any], name: str, default: Any) -> Any:
    cli_value = getattr(args, name.replace("-", "_"), None)
    if cli_value is not None:
        return cli_value
    return config.get(name.replace("-", "_"), default)


def summarize_checkpoint(records: Sequence[Any], args: argparse.Namespace, top_n: int) -> Dict[str, Any]:
    if args.checkpoint is None:
        return {}

    config = checkpoint_config(args.checkpoint)
    model = ViewPolicyModel(
        d_model=int(config_value(args, config, "d-model", 256)),
        n_heads=int(config_value(args, config, "n-heads", 4)),
        n_layers=int(config_value(args, config, "n-layers", 3)),
        d_feedforward=int(config_value(args, config, "d-feedforward", 512)),
        dropout=float(config_value(args, config, "dropout", 0.1)),
    )
    load_checkpoint(args.checkpoint, model)
    device = resolve_device(args.device)
    model.to(device)
    model.eval()

    dataset = DistillationRecordDataset(records, feature_mode=args.feature_mode)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    total = 0
    planner_action_counts: Counter = Counter()
    tau_counts: Counter = Counter()
    sigma_counts: Counter = Counter()
    gamma_counts: Counter = Counter()
    entropies: List[float] = []
    normalized_entropies: List[float] = []
    kl_values: List[float] = []
    expected_costs: List[float] = []
    tau_correct = 0
    sigma_correct = 0
    gamma_correct = 0
    joint_correct = 0

    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            with amp_context(device, args.amp):
                logits = model(batch)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            probs = log_probs.exp()
            q_t = batch["q_T"].float()
            q_t = q_t / q_t.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            pred_idx = probs.argmax(dim=-1)
            teacher_idx = batch["teacher_top_idx"].long()

            kl = (q_t * (q_t.clamp_min(1e-8).log() - log_probs)).sum(dim=-1)
            entropy = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1)
            cost = (probs * batch["action_costs"].float()).sum(dim=-1)
            kl_values.extend(float(x) for x in kl.detach().cpu().tolist())
            entropies.extend(float(x) for x in entropy.detach().cpu().tolist())
            normalized_entropies.extend(float(x / math.log(len(ALL_VIEW_ACTIONS))) for x in entropy.detach().cpu().tolist())
            expected_costs.extend(float(x) for x in cost.detach().cpu().tolist())

            pred_tau, pred_sigma, pred_gamma = action_index_to_axes(pred_idx)
            top_tau, top_sigma, top_gamma = action_index_to_axes(teacher_idx)
            tau_correct += int((pred_tau == top_tau).sum().item())
            sigma_correct += int((pred_sigma == top_sigma).sum().item())
            gamma_correct += int((pred_gamma == top_gamma).sum().item())
            joint_correct += int((pred_idx == teacher_idx).sum().item())

            pred_cpu = pred_idx.detach().cpu().tolist()
            for idx in pred_cpu:
                labels = axis_labels(int(idx))
                add_counter(planner_action_counts, action_name(int(idx)))
                add_counter(tau_counts, labels["tau"])
                add_counter(sigma_counts, labels["sigma"])
                add_counter(gamma_counts, labels["gamma"])
            total += int(pred_idx.numel())

    return {
        "checkpoint": str(args.checkpoint),
        "feature_mode": dataset.feature_mode,
        "num_records": total,
        "planner_top_actions": top_counter(planner_action_counts, total, top_n),
        "planner_selected_tau": top_counter(tau_counts, total, top_n),
        "planner_selected_sigma": top_counter(sigma_counts, total, top_n),
        "planner_selected_gamma": top_counter(gamma_counts, total, top_n),
        "planner_entropy": describe_values(entropies),
        "planner_normalized_entropy": describe_values(normalized_entropies),
        "planner_expected_cost": describe_values(expected_costs),
        "distillation_kl": describe_values(kl_values),
        "axis_accuracy_vs_teacher_top1": {
            "joint": pct(joint_correct, total),
            "tau": pct(tau_correct, total),
            "sigma": pct(sigma_correct, total),
            "gamma": pct(gamma_correct, total),
        },
    }


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def print_summary(summary: Mapping[str, Any], top_n: int) -> None:
    teacher = summary["teacher"]
    print("\nTeacher top tau:")
    for item in teacher["teacher_top_tau"][:top_n]:
        print(f"  {item['name']}: {item['pct']:.3f} ({item['count']})")
    print("Teacher top sigma:")
    for item in teacher["teacher_top_sigma"][:top_n]:
        print(f"  {item['name']}: {item['pct']:.3f} ({item['count']})")
    print("Teacher top gamma:")
    for item in teacher["teacher_top_gamma"][:top_n]:
        print(f"  {item['name']}: {item['pct']:.3f} ({item['count']})")
    ent = teacher.get("teacher_normalized_entropy", {})
    if ent:
        print(f"Teacher normalized entropy mean: {ent.get('mean', 0.0):.3f}")

    planner = summary.get("planner")
    if planner:
        print("\nPlanner selected tau:")
        for item in planner["planner_selected_tau"][:top_n]:
            print(f"  {item['name']}: {item['pct']:.3f} ({item['count']})")
        print("Planner selected sigma:")
        for item in planner["planner_selected_sigma"][:top_n]:
            print(f"  {item['name']}: {item['pct']:.3f} ({item['count']})")
        print("Planner selected gamma:")
        for item in planner["planner_selected_gamma"][:top_n]:
            print(f"  {item['name']}: {item['pct']:.3f} ({item['count']})")
        print("Axis accuracy vs teacher top-1:")
        for key, value in planner["axis_accuracy_vs_teacher_top1"].items():
            print(f"  {key}: {value:.3f}")


def main() -> int:
    args = parse_args()
    records = load_records(args.distill_data, preferred_keys=("distill_records", "records"))
    if args.max_records is not None:
        records = records[: args.max_records]
    if not records:
        raise ValueError("No distillation records found")

    task_by_traj = load_task_type_by_trajectory(args.trajectory_jsonl)
    teacher_summary = summarize_teacher(records, task_by_traj, args.top_n)
    planner_summary = summarize_checkpoint(records, args, args.top_n) if args.checkpoint else {}

    summary: Dict[str, Any] = {
        "distill_data": str(args.distill_data),
        "num_records": len(records),
        "teacher": teacher_summary,
    }
    if planner_summary:
        summary["planner"] = planner_summary

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print_summary(summary, args.top_n)
    if args.output_json is not None:
        write_json(args.output_json, summary)
        print(f"\nSaved diagnosis: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
