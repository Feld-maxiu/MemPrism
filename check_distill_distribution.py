import json
import os
import sys
from collections import Counter

import torch

from agent_system.view_compiler.view_types import ALL_VIEW_ACTIONS, view_action_to_dict


def load_jsonl(path: str):
    records = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Line {i} parse failed: {e}")
    return records


def axis_tuple(action_dict):
    return (
        str(action_dict.get("tau", "?")),
        str(action_dict.get("window", "?")),
        str(action_dict.get("filter", "?")),
        str(action_dict.get("gamma", "?")),
    )


def top_counter(counter, total, top_n=20):
    for key, count in counter.most_common(top_n):
        pct = count / total * 100 if total > 0 else 0
        print(f"  {key}: {count} ({pct:.1f}%)")


def summarize_teacher_top_actions(records):
    tau = Counter()
    window = Counter()
    filt = Counter()
    gamma = Counter()
    joint = Counter()
    k_counter = Counter()
    total_records = 0
    total_actions = 0

    for r in records:
        actions = r.get("teacher_top_actions") or []
        if not actions:
            continue
        total_records += 1
        k_counter[len(actions)] += 1
        for item in actions:
            a_view = item.get("a_view") if isinstance(item, dict) else None
            if not isinstance(a_view, dict):
                continue
            total_actions += 1
            t, w, f, g = axis_tuple(a_view)
            tau[t] += 1
            window[w] += 1
            filt[f] += 1
            gamma[g] += 1
            joint[(t, w, f, g)] += 1

    print()
    print("====== 候选视图动作 Top-K 分布 ======")
    print(f"含 teacher_top_actions 的记录数: {total_records}/{len(records)}")
    print("每条记录的 top-k 分布:")
    top_counter(k_counter, max(total_records, 1), top_n=10)
    print(f"候选视图动作总数: {total_actions}")

    print("\nTau(view type) 分布:")
    top_counter(tau, total_actions)
    print("\nWindow(time window) 分布:")
    top_counter(window, total_actions)
    print("\nFilter(outcome filter) 分布:")
    top_counter(filt, total_actions)
    print("\nGamma(granularity) 分布:")
    top_counter(gamma, total_actions)
    print("\nTop 20 联合动作分布:")
    top_counter(Counter({str(k): v for k, v in joint.items()}), total_actions)


def summarize_qt_mass(records):
    tau = Counter()
    window = Counter()
    filt = Counter()
    gamma = Counter()
    total_mass = 0.0

    action_dicts = [view_action_to_dict(a) for a in ALL_VIEW_ACTIONS]

    for r in records:
        q_t = r.get("q_T")
        if q_t is None:
            continue
        q = torch.as_tensor(q_t, dtype=torch.float32)
        if q.numel() != len(action_dicts):
            continue
        if q.sum().item() > 0:
            q = q / q.sum()
        for idx, mass in enumerate(q.tolist()):
            if mass <= 0:
                continue
            a = action_dicts[idx]
            t, w, f, g = axis_tuple(a)
            tau[t] += mass
            window[w] += mass
            filt[f] += mass
            gamma[g] += mass
            total_mass += mass

    print()
    print("====== q_T 软分布质量占比 ======")
    if total_mass <= 0:
        print("没有可用的 q_T")
        return

    def print_mass(counter, title):
        print(f"\n{title}:")
        for key, value in counter.most_common():
            pct = value / total_mass * 100
            print(f"  {key}: {value:.2f} ({pct:.1f}%)")

    print_mass(tau, "Tau(view type)")
    print_mass(window, "Window(time window)")
    print_mass(filt, "Filter(outcome filter)")
    print_mass(gamma, "Gamma(granularity)")


def summarize_reference_actions(records):
    action_types = Counter()
    total_ref = 0
    for r in records:
        ref = r.get("reference_next_action") or {}
        if isinstance(ref, str):
            try:
                ref = json.loads(ref)
            except Exception:
                ref = {}
        if not ref:
            continue
        total_ref += 1
        action_types[str(ref.get("action_type", "")).lower()] += 1

    print()
    print("====== 参考环境动作分布 ======")
    print(f"总 reference actions: {total_ref}")
    top_counter(action_types, max(total_ref, 1), top_n=10)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "logs/memcompiler/mind2web_distill_325.jsonl"
    if not os.path.exists(path):
        print(f"File not found: {path}")
        sys.exit(1)

    records = load_jsonl(path)
    print(f"Total records: {len(records)}")
    summarize_reference_actions(records)
    summarize_teacher_top_actions(records)
    summarize_qt_mass(records)


if __name__ == "__main__":
    main()
