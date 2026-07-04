"""Generate MemCompiler Step-D1 distillation records with a strong LLM.

This script creates offline teacher data:

1. Build one decision state from either a decision-record JSONL item or a
   trajectory prefix.
2. Ask a strong reference task policy for a canonical reference next action
   when no reference action is already present.
3. Ask the action-conditioned view teacher for top-k minimum-sufficient view
   labels.
4. Save dense 144-way q_T labels plus lightweight structural costs and encoder
   feature inputs that the D1 trainer can consume directly.

Secrets are read from environment variables only:
``OPENAI_API_KEY`` and ``OPENAI_BASE_URL``.
"""

from __future__ import annotations

import argparse
import http.client
import hashlib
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
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.event_stream.annotator import EventAnnotator  # noqa: E402
from agent_system.event_stream.event_stream import EventStream  # noqa: E402
from agent_system.event_stream.events import RawEvent  # noqa: E402
from agent_system.event_stream.mind2web_phi_input import build_mind2web_phi_event  # noqa: E402
from agent_system.view_compiler.view_types import (  # noqa: E402
    get_action_space_description,
    view_action_to_dict,
)
from agent_system.view_planner.encoder import (  # noqa: E402
    EventWindowSummarizer,
    extract_global_stats,
)
from agent_system.view_planner.training.bc_trainer import lightweight_structural_action_costs  # noqa: E402
from agent_system.view_planner.training.reference_actions import canonicalize_action  # noqa: E402
from agent_system.view_planner.training.teacher import (  # noqa: E402
    build_action_conditioned_view_teacher_prompt,
    normalize_teacher_distribution,
    teacher_distribution_to_dense,
    teacher_rationales_for_logging,
    teacher_top_actions,
    uniform_teacher_distribution,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate MemCompiler LLM-teacher distillation data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True, help="JSON/JSONL decision records or trajectories.")
    parser.add_argument("--output", type=Path, required=True, help="Output .pt file for train_memcompiler_view_planner.py.")
    parser.add_argument("--output-jsonl", type=Path, default=None, help="Optional human-readable JSONL log.")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.4"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--api-concurrency", type=int, default=8, help="Concurrent teacher/API requests for independent decisions.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--teacher-temperature", type=float, default=0.0)
    parser.add_argument("--json-mode", action="store_true", help="Send response_format=json_object to compatible APIs.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--target-vlm-spec", default="{}", help="JSON object passed to the view teacher.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--decision-stride", type=int, default=1)
    parser.add_argument("--max-steps-per-trajectory", type=int, default=None)
    parser.add_argument("--window-summary-channel", choices=["legacy", "action_frequency"], default="legacy")
    parser.add_argument("--prefer-existing-reference", action="store_true")
    parser.add_argument("--use-trajectory-actions-as-reference", action="store_true")
    parser.add_argument(
        "--offline-reference-only",
        "--require-existing-reference",
        dest="offline_reference_only",
        action="store_true",
        help="Require reference_next_action to already exist on every decision; never call the reference policy fallback.",
    )
    parser.add_argument("--keep-text", action="store_true", help="Keep observation/goal/event text in the .pt records.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--mock", action="store_true", help="No API calls; emit deterministic mock labels for smoke tests.")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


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


def first_present(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def dataclass_to_plain(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Mapping):
        return {k: dataclass_to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [dataclass_to_plain(v) for v in value]
    return value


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


def load_json_records(path: Path) -> List[Any]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8-sig") as f:
            return [json.loads(line) for line in f if line.strip()]
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, Mapping):
        for key in ("records", "data", "trajectories", "decision_records"):
            if key in data:
                return list(data[key])
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported input structure in {path}")


def event_mapping_to_raw(event: Mapping[str, Any], step_idx: int = 0) -> RawEvent:
    metadata = dict(first_present(event, ("m_t", "metadata", "meta"), {}) or {})
    metadata.setdefault("step_idx", step_idx)
    metadata.setdefault("timestamp", float(step_idx))
    observation = first_present(event, ("o_t", "observation", "obs", "state"), "")
    action = first_present(event, ("a_t", "action", "env_action"), "")
    result = first_present(event, ("y_t", "result", "feedback", "outcome", "next_observation"), "")
    after_observation = first_present(event, ("after_observation", "next_o_t", "after_o_t"), None)
    if "mind2web_phi_event" in event:
        metadata["mind2web_phi_event"] = event["mind2web_phi_event"]
        metadata.setdefault("dataset", "mind2web")
    elif after_observation is not None:
        metadata["mind2web_phi_event"] = build_mind2web_phi_event(
            before_observation=observation,
            action=action,
            after_observation=after_observation,
        )
        metadata.setdefault("dataset", "mind2web")
    return RawEvent(
        o_t=observation,
        a_t=action,
        y_t=result,
        r_t=first_present(event, ("r_t", "reward"), None),
        m_t=metadata,
    )


def build_event_stream(events: Sequence[Mapping[str, Any]], annotator: Optional[EventAnnotator] = None) -> EventStream:
    stream = EventStream(batch_size=1)
    annotator = annotator or EventAnnotator()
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


def hash_embed(text: Any, dim: int = 512) -> torch.Tensor:
    """Deterministic lightweight text features used until a real embedder is wired."""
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
            float(stats.get("failure_ratio", 0.0)),
            float(stats.get("state_change_ratio", 0.0)),
            float(stats.get("unique_entities_norm", 0.0)),
            float(stats.get("total_steps_norm", 0.0)),
            float(stats.get("recent_entity_hash", 0.0)),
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


def expand_decision_records(
    raw_records: Sequence[Any],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    decision_records: List[Dict[str, Any]] = []
    for rec_idx, raw in enumerate(raw_records):
        if not isinstance(raw, Mapping):
            continue
        if "steps" in raw and isinstance(raw["steps"], list):
            goal = first_present(raw, ("goal", "task_goal", "instruction", "task"), "")
            trajectory_id = first_present(raw, ("trajectory_id", "traj_id", "id"), f"traj_{rec_idx}")
            steps = list(raw["steps"])
            max_steps = len(steps) if args.max_steps_per_trajectory is None else min(len(steps), args.max_steps_per_trajectory)
            for step_idx in range(0, max_steps, max(1, args.decision_stride)):
                step = steps[step_idx]
                if not isinstance(step, Mapping):
                    continue
                prior_events = steps[:step_idx]
                reference = first_present(step, ("reference_next_action", "a_ref"), None)
                if reference is None and args.use_trajectory_actions_as_reference:
                    reference = first_present(step, ("a_t", "action", "env_action"), None)
                decision_records.append({
                    "sample_id": f"{trajectory_id}:{step_idx}",
                    "trajectory_id": trajectory_id,
                    "step_idx": step_idx,
                    "observation": first_present(step, ("o_t", "observation", "obs", "state"), ""),
                    "goal": goal,
                    "events": prior_events,
                    "reference_next_action": reference,
                })
        else:
            events = first_present(raw, ("events", "event_stream", "history", "prefix"), [])
            decision_records.append({
                "sample_id": first_present(raw, ("sample_id", "id"), f"record_{rec_idx}"),
                "trajectory_id": first_present(raw, ("trajectory_id", "traj_id"), None),
                "step_idx": first_present(raw, ("step_idx", "t"), None),
                "observation": first_present(raw, ("observation", "o_t", "obs", "state"), ""),
                "goal": first_present(raw, ("goal", "task_goal", "instruction", "task"), ""),
                "events": events,
                "reference_next_action": first_present(raw, ("reference_next_action", "a_ref"), None),
            })
    return decision_records


def build_reference_prompt(observation: Any, goal: Any, event_text: str) -> List[Dict[str, str]]:
    payload = {
        "observation": observation,
        "goal": goal,
        "event_stream_before_current_step": event_text,
        "output_schema": {
            "action_type": "click | type | navigate | submit | ...",
            "target": "string or null",
            "value": "string or null",
        },
    }
    return [
        {
            "role": "system",
            "content": (
                "You are a strong reference task policy for single-step agent decisions. "
                "Return one plausible reference next action as canonical JSON only. "
                "Do not call it an oracle action. Many correct paths may exist."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, indent=2),
        },
    ]


def call_reference_policy(
    client: Optional[OpenAICompatibleChatClient],
    observation: Any,
    goal: Any,
    event_text: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    if args.mock or client is None:
        return {"action_type": "click", "target": "mock_target", "value": None}
    content = client.chat(build_reference_prompt(observation, goal, event_text), temperature=args.temperature)
    return canonicalize_action(extract_json_object(content))


def call_view_teacher(
    client: Optional[OpenAICompatibleChatClient],
    observation: Any,
    goal: Any,
    event_text: str,
    reference_next_action: Mapping[str, Any],
    target_vlm_spec: Mapping[str, Any],
    args: argparse.Namespace,
):
    if args.mock or client is None:
        return uniform_teacher_distribution()[: args.top_k]
    prompt = build_action_conditioned_view_teacher_prompt(
        observation=observation,
        goal=goal,
        event_stream=event_text,
        reference_next_action=reference_next_action,
        target_vlm_spec=target_vlm_spec,
        action_space_description=get_action_space_description(),
        top_k=args.top_k,
        )
    base_system = (
        "Return valid JSON only. You may choose view actions only, never environment actions. "
        "Do not include markdown fences or commentary. Escape any inner double quotes inside string fields."
    )
    messages = [
        {"role": "system", "content": base_system},
        {"role": "user", "content": prompt},
    ]
    last_error: Optional[BaseException] = None
    for attempt in range(3):
        content = client.chat(messages, temperature=args.teacher_temperature)
        try:
            return normalize_teacher_distribution(extract_json_object(content), top_k=args.top_k)
        except Exception as exc:
            last_error = exc
            repair_messages = [
                {
                    "role": "system",
                    "content": (
                        "You repair malformed JSON. Return valid JSON only, with no markdown or commentary. "
                        "Preserve the original schema and meaning as closely as possible."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Repair this malformed teacher output into valid JSON.\n\n"
                        f"{content}"
                    ),
                },
            ]
            try:
                repaired = client.chat(repair_messages, temperature=0.0)
                return normalize_teacher_distribution(extract_json_object(repaired), top_k=args.top_k)
            except Exception as repair_exc:
                last_error = repair_exc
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
    raise RuntimeError(f"View teacher returned unparseable JSON after retries: {last_error}") from last_error


def tensor_record_to_jsonable(record: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in record.items():
        if torch.is_tensor(value):
            out[key] = value.detach().cpu().tolist()
        else:
            out[key] = dataclass_to_plain(value)
    return out


def load_existing_output(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    if isinstance(obj, Mapping):
        return list(obj.get("distill_records", obj.get("records", [])))
    if isinstance(obj, list):
        return obj
    return []


def save_outputs(path: Path, records: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": args.model,
        "base_url": args.base_url,
        "top_k": args.top_k,
        "num_records": len(records),
        "dataset_name": path.stem,
        "source_dataset": args.input.stem,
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


def build_distill_record(
    decision: Mapping[str, Any],
    client: Optional[OpenAICompatibleChatClient],
    target_vlm_spec: Mapping[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    events = decision.get("events") or []
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes, bytearray)):
        raise ValueError("events/history must be a list of event mappings")
    stream = build_event_stream([event for event in events if isinstance(event, Mapping)])
    event_text = stream_to_text([event for event in events if isinstance(event, Mapping)])
    observation = decision.get("observation", "")
    goal = decision.get("goal", "")

    reference = decision.get("reference_next_action")
    if reference is None and getattr(args, "offline_reference_only", False):
        raise ValueError(
            "offline-reference-only requires reference_next_action for every decision "
            f"(sample_id={decision.get('sample_id')!r}, trajectory_id={decision.get('trajectory_id')!r}, step_idx={decision.get('step_idx')!r})"
        )

    if reference is None or not args.prefer_existing_reference:
        if reference is None:
            reference = call_reference_policy(client, observation, goal, event_text, args)
        else:
            reference = canonicalize_action(reference)
    else:
        reference = canonicalize_action(reference)

    teacher_dist = call_view_teacher(
        client,
        observation,
        goal,
        event_text,
        reference,
        target_vlm_spec,
        args,
    )
    q_t = teacher_distribution_to_dense(teacher_dist)
    features = make_encoder_features(
        observation,
        goal,
        stream,
        window_summary_channel=args.window_summary_channel,
    )

    record: Dict[str, Any] = {
        "sample_id": decision.get("sample_id"),
        "trajectory_id": decision.get("trajectory_id"),
        "step_idx": decision.get("step_idx"),
        **features,
        "q_T": q_t,
        "action_costs": lightweight_structural_action_costs(stream).tolist(),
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


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    target_vlm_spec = json.loads(args.target_vlm_spec)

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

    raw_records = load_json_records(args.input)
    decisions = expand_decision_records(raw_records, args)
    if args.start_index:
        decisions = decisions[args.start_index :]
    if args.limit is not None:
        decisions = decisions[: args.limit]

    output_records: List[Dict[str, Any]] = load_existing_output(args.output) if args.resume else []
    seen_ids = {str(record.get("sample_id")) for record in output_records if record.get("sample_id") is not None}
    pending = [d for d in decisions if str(d.get("sample_id")) not in seen_ids]

    print(
        json.dumps(
            {
                "input_decisions": len(decisions),
                "already_done": len(output_records),
                "pending": len(pending),
                "model": args.model,
                "base_url": args.base_url,
                "mock": args.mock,
                "api_concurrency": args.api_concurrency,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    new_records: List[Dict[str, Any]] = []
    try:
        if not args.mock and args.api_concurrency > 1:
            with ThreadPoolExecutor(max_workers=args.api_concurrency, thread_name_prefix="distill-api") as executor:
                records_iter = executor.map(
                    lambda decision: build_distill_record(decision, client, target_vlm_spec, args),
                    pending,
                )
                for i, record in enumerate(records_iter, start=1):
                    output_records.append(record)
                    new_records.append(record)
                    if i % args.save_every == 0:
                        save_outputs(args.output, output_records, args)
                        append_jsonl(args.output_jsonl, new_records)
                        new_records = []
                        print(f"saved {len(output_records)} records -> {args.output}")
        else:
            for i, decision in enumerate(pending, start=1):
                record = build_distill_record(decision, client, target_vlm_spec, args)
                output_records.append(record)
                new_records.append(record)
                if i % args.save_every == 0:
                    save_outputs(args.output, output_records, args)
                    append_jsonl(args.output_jsonl, new_records)
                    new_records = []
                    print(f"saved {len(output_records)} records -> {args.output}")
    finally:
        save_outputs(args.output, output_records, args)
        append_jsonl(args.output_jsonl, new_records)
    print(f"done: saved {len(output_records)} records -> {args.output}")


if __name__ == "__main__":
    main()
