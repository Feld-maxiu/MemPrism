"""Generate MemCompiler D1 distillation records from alfworld reference policy data.

This script reads trajectory JSONL files with reference actions already recorded
(produced by a strong reference policy like GPT-5.4) and calls the
action-conditioned view teacher to generate 144-way q_T labels, lightweight
structural costs, and encoder feature inputs.

Usage (DeepSeek)::

    export DEEPSEEK_API_KEY=sk-...
    python scripts/generate_distill_from_reference_policy.py \\
        --preset deepseek \\
        --input data/memcompiler/reference_policy_alfworld_train500_gpt54_hist4_promptrev2_seed1.jsonl \\
        --output data/memcompiler/distill_alfworld_train500.pt \\
        --output-jsonl data/memcompiler/distill_alfworld_train500.jsonl

Usage (OpenAI)::

    export OPENAI_API_KEY=sk-...
    python scripts/generate_distill_from_reference_policy.py \\
        --preset openai \\
        --input data/memcompiler/reference_policy_alfworld_train500_gpt54_hist4_promptrev2_seed1.jsonl \\
        --output data/memcompiler/distill_alfworld_train500.pt \\
        --output-jsonl data/memcompiler/distill_alfworld_train500.jsonl

Usage (custom OpenAI-compatible endpoint)::

    python scripts/generate_distill_from_reference_policy.py \\
        --input data/memcompiler/reference_policy_alfworld_train500_gpt54_hist4_promptrev2_seed1.jsonl \\
        --output data/memcompiler/distill_alfworld_train500.pt \\
        --base-url https://your-endpoint/v1 \\
        --model your-model \\
        --api-key-env YOUR_API_KEY_ENV

Secrets are read from environment variables.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.event_stream.annotator import EventAnnotator
from agent_system.event_stream.event_stream import EventStream
from agent_system.event_stream.events import RawEvent
from agent_system.view_compiler.view_types import (
    get_action_space_description,
    view_action_to_dict,
)
from agent_system.view_planner.encoder import (
    EventWindowSummarizer,
    extract_global_stats,
)
from agent_system.view_planner.training.bc_trainer import lightweight_structural_action_costs
from agent_system.view_planner.training.reference_actions import canonicalize_action
from agent_system.view_planner.training.teacher import (
    build_action_conditioned_view_teacher_prompt,
    normalize_teacher_distribution,
    teacher_distribution_to_dense,
    teacher_rationales_for_logging,
    teacher_top_actions,
    uniform_teacher_distribution,
)


# ── API presets ──────────────────────────────────────────────────────────────

PRESETS: Dict[str, Dict[str, str]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-reasoner",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-5.4",
        "api_key_env": "OPENAI_API_KEY",
    },
}


# ── API client (same as generate_memcompiler_distill_data.py) ────────────────

class OpenAICompatibleChatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 120.0,
        max_retries: int = 4,
        retry_sleep: float = 2.0,
        json_mode: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self.json_mode = json_mode

    def chat(self, messages: Sequence[Mapping[str, str]], temperature: float = 0.0) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last_error: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read().decode("utf-8")
                data = json.loads(raw)
                return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    detail = ""
                last_error = RuntimeError(f"HTTP {exc.code} {exc.reason}: {detail[:2000]}")
                if 400 <= exc.code < 500 and exc.code != 429:
                    break
                if attempt >= self.max_retries:
                    break
                sleep_s = self.retry_sleep * (2 ** attempt) + random.random()
                time.sleep(sleep_s)
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                OSError,
                KeyError,
                json.JSONDecodeError,
            ) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                sleep_s = self.retry_sleep * (2 ** attempt) + random.random()
                time.sleep(sleep_s)
        raise RuntimeError(f"Chat completion failed after retries: {last_error}") from last_error


# ── JSON helpers ─────────────────────────────────────────────────────────────

def extract_json_object(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    decoder = json.JSONDecoder()
    last_error: Optional[BaseException] = None
    candidates = [text]

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])

    seen = set()
    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc

        for idx, ch in enumerate(candidate):
            if ch not in "{[":
                continue
            try:
                obj, _ = decoder.raw_decode(candidate[idx:])
                return obj
            except json.JSONDecodeError as exc:
                last_error = exc

    detail = f" ({last_error})" if last_error is not None else ""
    raise ValueError(f"Model output does not contain valid JSON{detail}: {text[:500]}")


def dataclass_to_plain(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Mapping):
        return {k: dataclass_to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [dataclass_to_plain(v) for v in value]
    return value


# ── Data helpers ─────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def first_present(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def event_mapping_to_raw(event: Mapping[str, Any], step_idx: int = 0) -> RawEvent:
    obs = first_present(event, ("o_t", "observation", "obs", "state"), "")
    action = first_present(event, ("a_t", "action", "env_action"), "")
    result = first_present(event, ("y_t", "result", "feedback", "outcome", "next_observation"), "")
    reward = first_present(event, ("r_t", "reward"), None)
    metadata = dict(first_present(event, ("m_t", "metadata", "meta"), {}) or {})
    metadata.setdefault("step_idx", step_idx)
    metadata.setdefault("timestamp", float(step_idx))
    return RawEvent(
        o_t=str(obs),
        a_t=str(action),
        y_t=str(result or ""),
        r_t=reward,
        m_t=metadata,
    )


def build_event_stream(events: Sequence[Mapping[str, Any]]) -> EventStream:
    stream = EventStream(batch_size=1)
    annotator = EventAnnotator()
    for i, event in enumerate(events):
        raw = event_mapping_to_raw(event, step_idx=i)
        stream.append(raw, annotator(raw), env_idx=0)
    return stream


def stream_to_text(events: Sequence[Mapping[str, Any]], max_chars: int = 12000) -> str:
    lines = []
    for i, event in enumerate(events):
        obs = first_present(event, ("o_t", "observation", "obs", "state"), "")
        action = first_present(event, ("a_t", "action", "env_action"), "")
        result = first_present(event, ("y_t", "result", "feedback", "outcome", "next_observation"), "")
        reward = first_present(event, ("r_t", "reward"), None)
        lines.append(f"[{i}] obs={obs!r}\n    action={action!r}\n    result={result!r}\n    reward={reward!r}")
    text = "\n".join(lines)
    if len(text) > max_chars:
        return text[-max_chars:]
    return text


# ── Encoder feature helpers ──────────────────────────────────────────────────

def hash_embed(text: Any, dim: int = 512) -> torch.Tensor:
    import hashlib
    text = "" if text is None else str(text)
    values = torch.zeros(dim, dtype=torch.float32)
    tokens = text.lower().split()
    if not tokens:
        tokens = [text.lower()]
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8", errors="ignore"), digest_size=16).digest()
        bucket = int.from_bytes(digest[:8], "little") % dim
        sign = 1.0 if digest[8] % 2 == 0 else -1.0
        values[bucket] += sign
    norm = values.norm().clamp_min(1.0)
    return values / norm


def global_stats_tensor(stream: EventStream) -> torch.Tensor:
    stats = extract_global_stats(stream)
    return torch.tensor(
        [
            float(stats["failure_ratio"]),
            float(stats["state_change_ratio"]),
            float(stats["unique_entities_norm"]),
            float(stats["total_steps_norm"]),
            float(stats["recent_entity_hash"]),
        ],
        dtype=torch.float32,
    )


def make_encoder_features(
    observation: Any,
    goal: Any,
    stream: EventStream,
    window_summary_channel: str = "legacy",
) -> Dict[str, torch.Tensor]:
    summarizer = EventWindowSummarizer(window_size=16, output_dim=128, channel=window_summary_channel)
    return {
        "obs_embed": hash_embed(observation, dim=512),
        "goal_embed": hash_embed(goal, dim=512),
        "window_summary": summarizer.summarize(stream),
        "global_stats": global_stats_tensor(stream),
    }


# ── View teacher call ────────────────────────────────────────────────────────

def call_view_teacher(
    client: Optional[OpenAICompatibleChatClient],
    observation: Any,
    goal: Any,
    event_text: str,
    reference_next_action: Mapping[str, Any],
    target_vlm_spec: Optional[Mapping[str, Any]],
    top_k: int,
    teacher_temperature: float = 0.0,
):
    if client is None:
        return uniform_teacher_distribution()[:top_k]
    action_space_description = get_action_space_description()
    prompt = build_action_conditioned_view_teacher_prompt(
        observation=observation,
        goal=goal,
        event_stream=event_text,
        reference_next_action=reference_next_action,
        target_vlm_spec=target_vlm_spec or {},
        action_space_description=action_space_description,
        top_k=top_k,
    )
    base_system = (
        "Return valid JSON only. You may choose view actions only, never environment actions. "
        "Do not include markdown fences or commentary. Escape any inner double quotes inside string fields."
    )
    messages = [
        {"role": "system", "content": base_system},
        {"role": "user", "content": prompt},
    ]
    for attempt in range(3):
        content = client.chat(messages, temperature=teacher_temperature)
        try:
            return normalize_teacher_distribution(extract_json_object(content), top_k=top_k)
        except Exception:
            if attempt == 0:
                repair_messages = [
                    {
                        "role": "system",
                        "content": (
                            "You repair malformed JSON. Return valid JSON only, "
                            "with no markdown or commentary. "
                            "Preserve the original schema and meaning as closely as possible."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Repair this malformed teacher output into valid JSON.\n\n{content}",
                    },
                ]
                try:
                    repaired = client.chat(repair_messages, temperature=0.0)
                    return normalize_teacher_distribution(extract_json_object(repaired), top_k=top_k)
                except Exception:
                    pass
            messages = [
                {"role": "system", "content": base_system},
                {
                    "role": "user",
                    "content": (
                        prompt
                        + "\n\nIMPORTANT: Your previous response was invalid JSON. "
                        + "Return strict JSON only and escape all inner double quotes in rationale strings."
                    ),
                },
            ]
    raise RuntimeError("View teacher returned unparseable JSON after retries")


# ── Core: build one distill record ───────────────────────────────────────────

def build_distill_record(
    traj: Mapping[str, Any],
    step_idx: int,
    client: OpenAICompatibleChatClient,
    target_vlm_spec: Optional[Mapping[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    steps = traj["steps"]
    step = steps[step_idx]
    prior_steps = steps[:step_idx]

    goal = str(traj.get("goal", ""))
    observation = str(step.get("observation", ""))
    reference_action_str = str(step.get("action", ""))

    event_text = stream_to_text(prior_steps)
    stream = build_event_stream(prior_steps)

    reference = canonicalize_action(reference_action_str)

    teacher_dist = call_view_teacher(
        client,
        observation,
        goal,
        event_text,
        reference,
        target_vlm_spec,
        args.top_k,
        args.teacher_temperature,
    )

    q_t = teacher_distribution_to_dense(teacher_dist)
    features = make_encoder_features(
        observation,
        goal,
        stream,
        window_summary_channel=args.window_summary_channel,
    )
    costs = lightweight_structural_action_costs(stream)

    trajectory_id = str(traj.get("trajectory_id", f"traj_{id(traj)}"))
    sample_id = f"{trajectory_id}:{step_idx}"

    record: Dict[str, Any] = {
        "sample_id": sample_id,
        "trajectory_id": trajectory_id,
        "step_idx": step_idx,
        **features,
        "q_T": q_t,
        "action_costs": costs.tolist() if torch.is_tensor(costs) else costs,
        "teacher_top_actions": [
            {"a_view": view_action_to_dict(action)}
            for action in teacher_top_actions(teacher_dist, k=min(3, args.top_k))
        ],
        "teacher_distribution": [item.to_record() for item in teacher_dist],
        "rationales_for_logging": teacher_rationales_for_logging(teacher_dist),
        "reference_next_action": dict(reference),
        "dataset_name": args.output.stem,
        "teacher_prompt_version": "evidence_first_v3",
    }
    if args.keep_text:
        record.update({
            "observation": observation,
            "goal": goal,
            "event_stream_text": event_text,
        })
    return record


def tensor_record_to_jsonable(record: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in record.items():
        if torch.is_tensor(value):
            out[key] = value.detach().cpu().tolist()
        else:
            out[key] = dataclass_to_plain(value)
    return out


def save_output(path: Path, records: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": args.model,
        "base_url": args.base_url,
        "top_k": args.top_k,
        "num_records": len(records),
        "dataset_name": path.stem,
        "teacher_prompt_version": "evidence_first_v3",
        "contains_api_key": False,
    }
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save({"distill_records": list(records), "metadata": metadata}, tmp_path)
    tmp_path.replace(path)


def append_jsonl(path: Optional[Path], records: Sequence[Mapping[str, Any]]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(tensor_record_to_jsonable(record), ensure_ascii=False) + "\n")


# ── Teacher distribution statistics ──────────────────────────────────────────

def print_teacher_stats(records: Sequence[Dict[str, Any]], args: argparse.Namespace) -> None:
    """Print a one-click summary of teacher view-action distribution."""

    tau_counts: Dict[str, float] = {}
    window_counts: Dict[str, float] = {}
    filter_counts: Dict[str, float] = {}
    gamma_counts: Dict[str, float] = {}
    combo_counts: Dict[str, float] = {}

    total_mass = 0.0
    n_records = 0

    for record in records:
        q_T = record.get("q_T")
        if q_T is None:
            continue
        n_records += 1
        if isinstance(q_T, list):
            q_arr = q_T
        elif torch.is_tensor(q_T):
            q_arr = q_T.detach().cpu().tolist()
        else:
            continue

        from agent_system.view_compiler.view_types import ALL_VIEW_ACTIONS
        for idx, mass in enumerate(q_arr):
            if mass <= 0 or idx >= len(ALL_VIEW_ACTIONS):
                continue
            va = ALL_VIEW_ACTIONS[idx]
            tau = va.view_type.name.lower().replace("_", " ")
            window = va.scope.time_window.name.lower().replace("_", " ")
            ofilter = va.scope.outcome_filter.name.lower().replace("_", " ")
            gamma = va.granularity.name.lower().replace("_", " ")
            combo = f"{tau} | {window} | {ofilter} | {gamma}"

            tau_counts[tau] = tau_counts.get(tau, 0) + mass
            window_counts[window] = window_counts.get(window, 0) + mass
            filter_counts[ofilter] = filter_counts.get(ofilter, 0) + mass
            gamma_counts[gamma] = gamma_counts.get(gamma, 0) + mass
            combo_counts[combo] = combo_counts.get(combo, 0) + mass
            total_mass += mass

    if n_records == 0 or total_mass <= 0:
        print("\n[stats] No teacher distribution data to report.")
        return

    norm = n_records

    print(f"\n{'='*70}")
    print(f" Teacher View-Action Distribution  (n={n_records} records)")
    print(f"{'='*70}")

    def _bar(label: str, mass: float) -> str:
        pct = mass / norm * 100
        bar_len = max(1, int(pct / 2))
        return f"  {label:<24s} {pct:5.1f}%  {'█' * bar_len}"

    print("\n── tau (view type) ──")
    for k in ["temporal trace", "action effect", "entity state", "dependency chain"]:
        if k in tau_counts:
            print(_bar(k.title(), tau_counts[k]))

    print("\n── sigma → window ──")
    for k in ["k1", "k2", "all"]:
        label = {"k1": "recent_short", "k2": "recent_long", "all": "all_history"}[k]
        if k in window_counts:
            print(_bar(label, window_counts[k]))

    print("\n── sigma → filter ──")
    for k in ["all", "exception", "state update", "no observed change"]:
        if k in filter_counts:
            print(_bar(k.replace(" ", "_"), filter_counts[k]))

    print("\n── gamma (granularity) ──")
    for k in ["coarse", "medium", "fine"]:
        if k in gamma_counts:
            print(_bar(k, gamma_counts[k]))

    # Cross table: tau x filter
    print(f"\n── tau × filter cross-table (avg mass %) ──")
    tau_keys = ["temporal trace", "action effect", "entity state", "dependency chain"]
    filter_keys = ["all", "exception", "state update", "no observed change"]
    header = f"{'':>20s}" + "".join(f"{f:>14s}" for f in filter_keys)
    print(header)
    for tau in tau_keys:
        row = f"{tau.title():>20s}"
        for fk in filter_keys:
            cross_key = f"{tau} | {fk}"
            # Recompute from records
            cross_mass = 0.0
            for record in records:
                q_T = record.get("q_T")
                if q_T is None:
                    continue
                if isinstance(q_T, list):
                    q_arr = q_T
                elif torch.is_tensor(q_T):
                    q_arr = q_T.detach().cpu().tolist()
                else:
                    continue
                from agent_system.view_compiler.view_types import ALL_VIEW_ACTIONS
                for idx, mass in enumerate(q_arr):
                    if mass <= 0 or idx >= len(ALL_VIEW_ACTIONS):
                        continue
                    va = ALL_VIEW_ACTIONS[idx]
                    t = va.view_type.name.lower().replace("_", " ")
                    f = va.scope.outcome_filter.name.lower().replace("_", " ")
                    if t == tau and f == fk:
                        cross_mass += mass
            row += f" {cross_mass / norm * 100:6.1f}%{'':6s}"
        print(row)

    # Top-N combos
    print(f"\n── top-{args.stats_top_n} view actions (by avg mass %) ──")
    sorted_combos = sorted(combo_counts.items(), key=lambda x: x[1], reverse=True)
    for i, (combo, mass) in enumerate(sorted_combos[:args.stats_top_n], start=1):
        print(f"  {i:>2d}. {combo:<48s} {mass / norm * 100:5.1f}%")

    # Top-1 teacher pick distribution
    print(f"\n── top-1 teacher pick (argmax per decision step) ──")
    top1_tau: Dict[str, int] = {}
    top1_total = 0
    for record in records:
        q_T = record.get("q_T")
        if q_T is None:
            continue
        if isinstance(q_T, list):
            q_arr = q_T
        elif torch.is_tensor(q_T):
            q_arr = q_T.detach().cpu().tolist()
        else:
            continue
        best_idx = max(range(len(q_arr)), key=lambda i: q_arr[i])
        from agent_system.view_compiler.view_types import ALL_VIEW_ACTIONS
        if best_idx < len(ALL_VIEW_ACTIONS):
            va = ALL_VIEW_ACTIONS[best_idx]
            tau = va.view_type.name.lower().replace("_", " ")
            top1_tau[tau] = top1_tau.get(tau, 0) + 1
            top1_total += 1

    if top1_total > 0:
        for k in ["temporal trace", "action effect", "entity state", "dependency chain"]:
            cnt = top1_tau.get(k, 0)
            print(f"  {k.title():>24s}  {cnt:>5d}  ({cnt / top1_total * 100:5.1f}%)")

    print(f"\n{'='*70}\n")


# ── Task dispatch ────────────────────────────────────────────────────────────

def collect_tasks(
    trajectories: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    for traj in trajectories:
        steps = traj.get("steps", [])
        if not isinstance(steps, list):
            continue
        max_s = len(steps) if args.max_steps <= 0 else min(args.max_steps, len(steps))
        for s in range(0, max_s, args.step_stride):
            tasks.append({"traj": traj, "step_idx": s})
    return tasks


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate MemCompiler D1 distill records from alfworld reference policy data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True, nargs="+",
                        help="Reference policy JSONL file(s).")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output .pt file for train_memcompiler_view_planner.py.")
    parser.add_argument("--output-jsonl", type=Path, default=None,
                        help="Optional human-readable JSONL log.")
    parser.add_argument("--preset", choices=["deepseek", "openai"], default=None,
                        help="Convenience preset for common APIs (overrides --base-url/--model/--api-key-env).")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.4"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--api-concurrency", type=int, default=8)
    parser.add_argument("--teacher-temperature", type=float, default=0.0)
    parser.add_argument("--json-mode", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--target-vlm-spec", default="{}",
                        help="JSON object passed to the view teacher.")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Max steps per trajectory (0 = all).")
    parser.add_argument("--step-stride", type=int, default=1,
                        help="Only process every Nth step per trajectory.")
    parser.add_argument("--window-summary-channel", choices=["legacy", "action_frequency"], default="legacy")
    parser.add_argument("--keep-text", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--mock", action="store_true",
                        help="No API calls; emit deterministic mock labels.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit", type=int, default=0,
                        help="Max total tasks (0 = all).")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--stats-only", action="store_true",
                        help="Skip generation; only print teacher distribution statistics from existing output.")
    parser.add_argument("--stats-top-n", type=int, default=10,
                        help="Show top-N tau x filter x gamma combos in stats.")
    return parser.parse_args()


def load_existing_output(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    # JSONL file: load line by line
    if path.suffix.lower() in (".jsonl", ".jsonlines"):
        return load_jsonl(path)
    # PT/PKL file: torch load
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    except Exception:
        # Fallback: try JSONL even if suffix doesn't match
        return load_jsonl(path)
    if isinstance(obj, Mapping):
        return list(obj.get("distill_records", obj.get("records", [])))
    if isinstance(obj, list):
        return obj
    return []


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    if args.preset:
        preset = PRESETS[args.preset]
        args.base_url = preset["base_url"]
        args.model = preset["model"]
        args.api_key_env = preset["api_key_env"]

    target_vlm_spec = json.loads(args.target_vlm_spec)

    # ── stats-only mode: just load existing output and print stats ────────
    if args.stats_only:
        stats_source = args.output_jsonl if args.output_jsonl.exists() else args.output
        if not stats_source.exists():
            print(f"Output file not found: {stats_source}", file=sys.stderr)
            raise SystemExit(1)
        records = load_existing_output(stats_source)
        print(f"Loaded {len(records)} existing records from {stats_source}")
        print_teacher_stats(records, args)
        return

    trajectories: List[Dict[str, Any]] = []
    for path in args.input:
        trajectories.extend(load_jsonl(path))
    print(f"Loaded {len(trajectories)} trajectories from {len(args.input)} file(s)")

    tasks = collect_tasks(trajectories, args)
    print(f"Collected {len(tasks)} decision tasks")

    if args.start_index:
        tasks = tasks[args.start_index:]
    if args.limit > 0:
        tasks = tasks[: args.limit]

    client: Optional[OpenAICompatibleChatClient] = None
    if not args.mock:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing API key env var: {args.api_key_env}")
        client = OpenAICompatibleChatClient(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            timeout=args.timeout,
            max_retries=args.max_retries,
            retry_sleep=args.retry_sleep,
            json_mode=args.json_mode,
        )

    output_records: List[Dict[str, Any]] = load_existing_output(args.output) if args.resume else []
    seen_ids = {str(r.get("sample_id")) for r in output_records if r.get("sample_id") is not None}
    pending = [t for t in tasks if str(_task_id(t)) not in seen_ids]

    print(json.dumps({
        "total_tasks": len(tasks),
        "already_done": len(output_records),
        "pending": len(pending),
        "model": args.model,
        "base_url": args.base_url,
        "mock": args.mock,
        "api_concurrency": args.api_concurrency,
    }, ensure_ascii=False, indent=2))

    new_records: List[Dict[str, Any]] = []

    def _build(task: Dict[str, Any]) -> Dict[str, Any]:
        return build_distill_record(
            task["traj"], task["step_idx"],
            client, target_vlm_spec, args,
        )

    try:
        if not args.mock and args.api_concurrency > 1:
            with ThreadPoolExecutor(max_workers=args.api_concurrency, thread_name_prefix="d1-api") as executor:
                for i, record in enumerate(executor.map(_build, pending), start=1):
                    output_records.append(record)
                    new_records.append(record)
                    if i % args.save_every == 0:
                        save_output(args.output, output_records, args)
                        append_jsonl(args.output_jsonl, new_records)
                        new_records = []
                        print(f"saved {len(output_records)} records -> {args.output}")
        else:
            for i, task in enumerate(pending, start=1):
                record = _build(task)
                output_records.append(record)
                new_records.append(record)
                if i % args.save_every == 0:
                    save_output(args.output, output_records, args)
                    append_jsonl(args.output_jsonl, new_records)
                    new_records = []
                    print(f"saved {len(output_records)} records -> {args.output}")
    finally:
        save_output(args.output, output_records, args)
        append_jsonl(args.output_jsonl, new_records)

    print(f"done: saved {len(output_records)} records -> {args.output}")

    # ── print teacher distribution statistics ─────────────────────────────
    print_teacher_stats(output_records, args)


def _task_id(task: Dict[str, Any]) -> str:
    traj = task["traj"]
    return f"{traj.get('trajectory_id', '')}:{task['step_idx']}"


if __name__ == "__main__":
    main()
