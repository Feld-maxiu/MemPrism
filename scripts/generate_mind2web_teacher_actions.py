#!/usr/bin/env python3
"""Generate Mind2Web Step-B teacher view actions from offline human trajectories.

The input contract is fixed for each decision:

1. current step observation (from current ``o_t``)
2. task goal
3. prior events before the current step
4. current step ``reference_next_action`` (human expert action)
5. prior expert actions extracted from those prior events

The teacher model returns candidate view types / soft labels for the current
decision. By default this script uses the DeepSeek OpenAI-compatible API.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.event_stream.mind2web_observation_summary import (  # noqa: E402
    diff_mind2web_summaries,
    summarize_mind2web_observation,
)


PRESETS: Dict[str, Dict[str, str]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-5.4",
        "api_key_env": "OPENAI_API_KEY",
    },
}

_ACTION_RE = re.compile(
    r"^\s*(?P<action_type>[A-Za-z_][A-Za-z0-9_-]*)"
    r"(?:\s*\[(?P<target>[^\]]*)\])?"
    r"(?:\s*(?:=|:)\s*(?P<value>.*))?\s*$"
)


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
                time.sleep(self.retry_sleep * (2 ** attempt) + random.random())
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
                time.sleep(self.retry_sleep * (2 ** attempt) + random.random())
        raise RuntimeError(f"Chat completion failed after retries: {last_error}") from last_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Mind2Web teacher view-action labels from offline human trajectories.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True, help="Mind2Web trajectory JSONL from prepare_mind2web_reference_trajectories.py")
    parser.add_argument("--output", type=Path, required=True, help="Output .pt file with distill records.")
    parser.add_argument("--output-jsonl", type=Path, default=None, help="Optional JSONL log of teacher outputs.")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="deepseek")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--api-concurrency", type=int, default=8)
    parser.add_argument("--teacher-temperature", type=float, default=0.0)
    parser.add_argument("--json-mode", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--target-vlm-spec", default='{"model":"target_vlm","frozen":true}')
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--decision-stride", type=int, default=1)
    parser.add_argument("--max-steps-per-trajectory", type=int, default=None)
    parser.add_argument("--window-summary-channel", choices=["legacy", "action_frequency"], default="action_frequency")
    parser.add_argument("--phi-backend", choices=["qwen", "api", "vllm"], default="vllm")
    parser.add_argument("--qwen-model-path", default="/home/Administrator/models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--phi-api-base", default="http://localhost:8001/v1")
    parser.add_argument("--phi-model-name", default="/home/Administrator/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--phi-max-new-tokens", type=int, default=1024)
    parser.add_argument("--phi-timeout", type=int, default=300)
    parser.add_argument("--offline-reference-only", action="store_true", default=True)
    parser.add_argument("--keep-text", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def load_json_records(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def first_present(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def normalize_action_field(value: Any, lowercase: bool = True) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null"}:
        return None
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        text = text[1:-1]
    text = re.sub(r"\s+", " ", text).strip()
    if lowercase:
        text = text.lower()
    return text or None


def canonicalize_action(action: Any) -> Dict[str, Optional[str]]:
    if isinstance(action, bytes):
        action = action.decode("utf-8", errors="replace")
    if isinstance(action, str):
        text = action.strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                return canonicalize_action(json.loads(text))
            except json.JSONDecodeError:
                pass
        match = _ACTION_RE.match(text)
        if match:
            action_type = match.group("action_type")
            target = match.group("target")
            value = match.group("value")
            if target is None and value is None:
                parts = text.split(maxsplit=1)
                if len(parts) == 2:
                    action_type, target = parts
            return {
                "action_type": normalize_action_field(action_type, lowercase=True),
                "target": normalize_action_field(target, lowercase=True),
                "value": normalize_action_field(value, lowercase=False),
            }
        return {"action_type": normalize_action_field(text, lowercase=True), "target": None, "value": None}
    if isinstance(action, dict):
        action_type = action.get("action_type") or action.get("type") or action.get("name") or action.get("verb")
        target = action.get("target") or action.get("element") or action.get("selector") or action.get("object")
        value = action.get("value", action.get("text", action.get("input")))
        return {
            "action_type": normalize_action_field(action_type, lowercase=True),
            "target": normalize_action_field(target, lowercase=True),
            "value": normalize_action_field(value, lowercase=False),
        }
    return {"action_type": normalize_action_field(action, lowercase=True), "target": None, "value": None}


def parse_jsonish(value: Any) -> Any:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return value


def parse_candidate_attributes(raw_attributes: Any) -> Dict[str, Any]:
    if isinstance(raw_attributes, Mapping):
        return dict(raw_attributes)
    parsed = parse_jsonish(raw_attributes)
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def first_label_from_attributes(attrs: Mapping[str, Any]) -> Optional[str]:
    for key in ("title", "aria-label", "aria_label", "name", "placeholder", "value", "text", "alt"):
        value = normalize_action_field(attrs.get(key), lowercase=False)
        if value:
            return value
    return None


def focus_kind_from_tag(tag: Any, attrs: Mapping[str, Any]) -> Optional[str]:
    tag_text = str(tag or "").strip().lower()
    if tag_text == "a":
        return "link"
    if tag_text == "button":
        return "button"
    if tag_text == "select":
        return "combobox"
    if tag_text == "option":
        return "option"
    if tag_text == "textarea":
        return "textbox"
    if tag_text == "input":
        input_type = str(attrs.get("type") or "text").strip().lower()
        if input_type == "search":
            return "searchbox"
        if input_type in {"button", "submit"}:
            return "button"
        if input_type in {"checkbox", "radio"}:
            return input_type
        return "textbox"
    return tag_text or None


def summarize_mind2web_outcome(value: Any) -> Dict[str, Any]:
    parsed = parse_jsonish(value)
    if not isinstance(parsed, Mapping):
        return {"raw": str(value)[:240] if value is not None else None}

    executed = parsed.get("executed_operation") or parsed.get("operation") or {}
    executed_op = None
    executed_value = None
    if isinstance(executed, Mapping):
        executed_op = normalize_action_field(executed.get("op") or executed.get("original_op"), lowercase=False)
        executed_value = normalize_action_field(executed.get("value"), lowercase=False)

    target = parsed.get("target") or {}
    target_label = None
    target_kind = None
    if isinstance(target, Mapping):
        attrs = parse_candidate_attributes(target.get("attributes"))
        target_label = first_label_from_attributes(attrs)
        target_kind = focus_kind_from_tag(target.get("tag"), attrs)

    return {
        "executed_op": executed_op,
        "executed_value": executed_value,
        "target_label": target_label,
        "target_kind": target_kind,
        "action_uid": parsed.get("action_uid"),
    }


def summarize_mind2web_transition_result(
    raw_result: Any,
    current_summary: Mapping[str, Any],
    next_observation: Any = None,
) -> Dict[str, Any]:
    """Build the action-after-result summary that phi sees as ``y_t``.

    ALFWorld feeds phi the observation/result returned after executing an
    action. Mind2Web is offline, so the equivalent result for a prior action is
    the next dataset snapshot, compressed with the same rule summary used for
    observations.
    """
    outcome = summarize_mind2web_outcome(raw_result)
    if next_observation is None:
        return outcome
    next_summary = summarize_for_phi(next_observation)
    return {
        **outcome,
        "next_summary": next_summary,
        "summary_delta": diff_mind2web_summaries(current_summary, next_summary),
    }


def compact_snapshot_summary(value: Any, max_chars: int = 1200) -> Dict[str, Any]:
    text = str(value or "")
    labels = []
    for match in re.finditer(r'-\s*(?P<role>\w+)\s+"(?P<label>[^"]+)"', text):
        label = match.group("label").strip()
        if label and label not in labels:
            labels.append(label)
        if len(labels) >= 12:
            break
    lower = text.lower()
    return {
        "schema": "mind2web_compact_snapshot_summary.v1",
        "surface_state": "compact_snapshot" if text.strip() else "empty_snapshot",
        "focus_label": labels[0] if labels else None,
        "focus_kind": None,
        "visible_ctas": labels,
        "state_flags": {
            "has_form": any(term in lower for term in ("textbox", "combobox", "searchbox", "textarea")),
            "has_search": "search" in lower,
            "menu_open": "menu" in lower,
        },
        "focal_text": text[:max_chars],
    }


def summarize_for_phi(value: Any) -> Dict[str, Any]:
    summary = summarize_mind2web_observation(value)
    if any(summary.get(key) for key in ("focus_label", "page_topic", "visible_ctas", "landmarks", "focal_text")):
        return summary
    return compact_snapshot_summary(value)


def json_for_phi(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def extract_json_object(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    decoder = json.JSONDecoder()
    candidates = [text]
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])

    last_error: Optional[BaseException] = None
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


def build_mind2web_teacher_payload(traj: Mapping[str, Any], step_idx: int) -> Dict[str, Any]:
    steps = list(traj.get("steps") or [])
    step = steps[step_idx]
    trajectory_id = str(first_present(traj, ("trajectory_id", "traj_id", "id"), ""))
    goal = str(first_present(traj, ("goal", "task_goal", "instruction", "task"), ""))
    current_ref_raw = first_present(step, ("reference_next_action", "a_ref", "a_t", "action"), None)
    reference_next_action = canonicalize_action(current_ref_raw) if current_ref_raw is not None else None
    observation = str(first_present(step, ("o_t", "observation", "obs", "state"), ""))
    observation_summary = summarize_mind2web_observation(observation)

    prior_events: List[Dict[str, Any]] = []
    prior_expert_actions: List[Dict[str, Any]] = []
    prior_summary_events: List[Dict[str, Any]] = []
    for prior_idx, prior_step in enumerate(steps[:step_idx]):
        expert_raw = first_present(prior_step, ("reference_next_action", "a_ref", "a_t", "action"), None)
        expert_action = canonicalize_action(expert_raw) if expert_raw is not None else None
        prior_observation = str(first_present(prior_step, ("o_t", "observation", "obs", "state"), ""))
        prior_result = str(first_present(prior_step, ("y_t", "result", "feedback", "outcome", "next_observation"), ""))
        prior_summary = summarize_mind2web_observation(prior_observation)
        next_step = steps[prior_idx + 1] if prior_idx + 1 < len(steps) else None
        next_observation = (
            first_present(next_step, ("o_t", "observation", "obs", "state"), None)
            if isinstance(next_step, Mapping)
            else None
        )
        outcome_summary = summarize_mind2web_transition_result(
            prior_result,
            prior_summary,
            next_observation=next_observation,
        )
        event_record = {
            "step_idx": prior_idx,
            "o_t": prior_observation,
            "a_t": first_present(prior_step, ("a_t", "action", "env_action"), expert_raw),
            "y_t": prior_result,
            "observation_summary": prior_summary,
            "outcome_summary": outcome_summary,
            "expert_action": expert_action,
            "expert_action_repr": first_present(
                first_present(prior_step, ("metadata", "m_t"), {}) or {},
                ("human_action_repr",),
                None,
            ),
        }
        prior_events.append(event_record)
        prior_summary_events.append(
            {
                "step_idx": prior_idx,
                "summary": prior_summary,
                "expert_action": expert_action,
                "expert_action_repr": event_record["expert_action_repr"],
                "outcome_summary": outcome_summary,
            }
        )
        if expert_action is not None:
            prior_expert_actions.append({"step_idx": prior_idx, "expert_action": expert_action})

    summary_timeline = [{"step_idx": item["step_idx"], "summary": item["summary"]} for item in prior_summary_events]
    summary_timeline.append({"step_idx": step_idx, "summary": observation_summary})
    summary_diffs = []
    for idx in range(1, len(summary_timeline)):
        previous = summary_timeline[idx - 1]
        current = summary_timeline[idx]
        summary_diffs.append(
            {
                "from_step_idx": previous["step_idx"],
                "to_step_idx": current["step_idx"],
                "delta": diff_mind2web_summaries(previous["summary"], current["summary"]),
            }
        )

    return {
        "sample_id": f"{trajectory_id}:{step_idx}",
        "trajectory_id": trajectory_id,
        "step_idx": step_idx,
        "observation": observation,
        "observation_summary": observation_summary,
        "observation_stats": {
            "summary_chars": len(json.dumps(observation_summary, ensure_ascii=False)),
            "raw_observation_chars": len(observation),
        },
        "goal": goal,
        "prior_events": prior_events,
        "prior_summary_events": prior_summary_events,
        "prior_expert_actions": prior_expert_actions,
        "summary_diffs": summary_diffs,
        "reference_next_action": reference_next_action,
        "reference_next_action_repr": first_present(
            first_present(step, ("metadata", "m_t"), {}) or {},
            ("human_action_repr",),
            None,
        ),
    }


def build_teacher_event_context(payload: Mapping[str, Any]) -> str:
    if "prior_summary_events" in payload:
        return json.dumps(
            {
                "prior_summary_events": payload.get("prior_summary_events", []),
                "prior_expert_actions": payload.get("prior_expert_actions", []),
                "summary_diffs": payload.get("summary_diffs", []),
            },
            ensure_ascii=False,
            indent=2,
        )
    return json.dumps(
        {
            "prior_events": payload.get("prior_events", []),
            "prior_expert_actions": payload.get("prior_expert_actions", []),
        },
        ensure_ascii=False,
        indent=2,
    )


def resolve_api_config(args: argparse.Namespace) -> Dict[str, str]:
    preset = PRESETS[args.preset]
    return {
        "base_url": args.base_url or preset["base_url"],
        "model": args.model or preset["model"],
        "api_key_env": args.api_key_env or preset["api_key_env"],
    }


def build_client(args: argparse.Namespace) -> Optional[OpenAICompatibleChatClient]:
    if args.mock:
        return None
    config = resolve_api_config(args)
    api_key = os.environ.get(config["api_key_env"])
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {config['api_key_env']}")
    return OpenAICompatibleChatClient(
        base_url=config["base_url"],
        api_key=api_key,
        model=config["model"],
        timeout=args.timeout,
        max_retries=args.max_retries,
        retry_sleep=args.retry_sleep,
        json_mode=args.json_mode,
    )


_PHI_ANNOTATOR_LOCAL = threading.local()


def get_phi_annotator(args: argparse.Namespace):
    cache_key = (
        args.phi_backend,
        args.qwen_model_path,
        args.phi_api_base,
        args.phi_model_name,
        args.phi_max_new_tokens,
        args.phi_timeout,
    )
    cached_key = getattr(_PHI_ANNOTATOR_LOCAL, "cache_key", None)
    cached = getattr(_PHI_ANNOTATOR_LOCAL, "annotator", None)
    if cached is not None and cached_key == cache_key:
        return cached

    from scripts.evaluate_optical_view_vs_text_mind2web import _build_phi_annotator

    annotator, enabled = _build_phi_annotator(args)
    if not enabled:
        raise ValueError("Mind2Web Step-B planner features require an enabled phi annotator")

    _PHI_ANNOTATOR_LOCAL.cache_key = cache_key
    _PHI_ANNOTATOR_LOCAL.annotator = annotator
    return annotator


def annotator_stats(annotator: Any) -> Dict[str, Any]:
    stats = getattr(annotator, "stats", None)
    if isinstance(stats, dict):
        return dict(stats)
    return {}


def require_phi_annotation_success(
    annotator: Any,
    before: Mapping[str, Any],
    *,
    context: str,
) -> None:
    after = annotator_stats(annotator)
    if not after:
        return
    model_invalid_delta = int(after.get("model_invalid", 0)) - int(before.get("model_invalid", 0))
    rule_only_delta = int(after.get("rule_only", 0)) - int(before.get("rule_only", 0))
    if model_invalid_delta > 0 or rule_only_delta > 0:
        last_error = str(after.get("last_model_error") or "").strip()
        detail = f": {last_error}" if last_error else ""
        raise RuntimeError(
            f"Mind2Web phi annotation failed during {context}{detail}. "
            "Refusing to continue with rule-only/no-delta events. "
            "Check --phi-api-base, --phi-model-name, and results/phi_invalid_samples.jsonl."
        )


def build_feature_event_stream(prior_events: Sequence[Mapping[str, Any]], annotator: Any):
    from agent_system.event_stream.event_stream import EventStream
    from scripts.evaluate_optical_view_vs_text_mind2web import _append_step_to_stream

    stream = EventStream(batch_size=1)
    for event_idx, event in enumerate(prior_events):
        if not isinstance(event, Mapping):
            continue
        observation_summary = event.get("observation_summary")
        if observation_summary is None:
            observation_summary = summarize_for_phi(first_present(event, ("o_t", "observation", "obs", "state"), ""))
        outcome_summary = event.get("outcome_summary")
        if outcome_summary is None:
            outcome_summary = summarize_mind2web_outcome(
                first_present(event, ("y_t", "result", "feedback", "outcome", "next_observation"), "")
            )
        expert_action = event.get("expert_action")
        if expert_action is None:
            expert_action = canonicalize_action(first_present(event, ("a_t", "action", "env_action"), None))
        step = {
            "o_t": json_for_phi(observation_summary),
            "a_t": json_for_phi(expert_action) if isinstance(expert_action, Mapping) else expert_action,
            "y_t": json_for_phi(outcome_summary),
            "r_t": first_present(event, ("r_t", "reward"), 1.0),
            "metadata": {
                "dataset": "mind2web",
                "human_action_repr": event.get("expert_action_repr"),
                "summary_source": "mind2web_observation_summary",
            },
        }
        before_stats = annotator_stats(annotator)
        _append_step_to_stream(stream, step, event_idx, annotator=annotator)
        require_phi_annotation_success(
            annotator,
            before_stats,
            context=f"Step-B prior event {event_idx}",
        )
    return stream


def build_feature_inputs(
    observation: Any,
    goal: Any,
    prior_events: Sequence[Mapping[str, Any]],
    window_summary_channel: str,
    args: argparse.Namespace,
):
    from scripts.generate_memcompiler_distill_data import make_encoder_features, lightweight_structural_action_costs

    annotator = get_phi_annotator(args)
    stream = build_feature_event_stream(prior_events, annotator)
    features = make_encoder_features(
        json_for_phi(summarize_for_phi(observation)),
        goal,
        stream,
        window_summary_channel=window_summary_channel,
    )
    costs = lightweight_structural_action_costs(stream)
    return stream, features, costs


def call_view_teacher(
    client: Optional[OpenAICompatibleChatClient],
    payload: Mapping[str, Any],
    target_vlm_spec: Mapping[str, Any],
    args: argparse.Namespace,
):
    from agent_system.view_planner.training.teacher import (
        build_mind2web_action_conditioned_view_teacher_prompt,
        normalize_teacher_distribution,
        uniform_teacher_distribution,
    )

    if client is None:
        return uniform_teacher_distribution()[: args.top_k]

    prompt = build_mind2web_action_conditioned_view_teacher_prompt(
        current_summary=payload.get("observation_summary") or summarize_mind2web_observation(payload["observation"]),
        goal=payload["goal"],
        history=payload.get("prior_summary_events", []),
        reference_next_action=dict(payload["reference_next_action"]),
        summary_diffs=payload.get("summary_diffs", []),
        observation_stats=payload.get("observation_stats", {}),
        target_vlm_spec=target_vlm_spec,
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
                {"role": "user", "content": f"Repair this malformed teacher output into valid JSON.\n\n{content}"},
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


def build_teacher_record(
    payload: Mapping[str, Any],
    client: Optional[OpenAICompatibleChatClient],
    target_vlm_spec: Mapping[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    from agent_system.view_compiler.view_types import view_action_to_dict
    from agent_system.view_planner.training.teacher import (
        teacher_distribution_to_dense,
        teacher_rationales_for_logging,
        teacher_top_actions,
    )

    reference = payload.get("reference_next_action")
    if reference is None and args.offline_reference_only:
        raise ValueError(
            "offline-reference-only requires reference_next_action for every decision "
            f"(sample_id={payload.get('sample_id')!r}, trajectory_id={payload.get('trajectory_id')!r}, step_idx={payload.get('step_idx')!r})"
        )
    if reference is None:
        raise ValueError("Mind2Web teacher generation requires reference_next_action")

    _, features, costs = build_feature_inputs(
        observation=payload["observation"],
        goal=payload["goal"],
        prior_events=payload.get("prior_events", []),
        window_summary_channel=args.window_summary_channel,
        args=args,
    )
    teacher_dist = call_view_teacher(client, payload, target_vlm_spec, args)

    record: Dict[str, Any] = {
        "sample_id": payload["sample_id"],
        "trajectory_id": payload["trajectory_id"],
        "step_idx": payload["step_idx"],
        **features,
        "q_T": teacher_distribution_to_dense(teacher_dist),
        "action_costs": costs.tolist() if hasattr(costs, "tolist") else costs,
        "teacher_top_actions": [
            {"a_view": view_action_to_dict(action)}
            for action in teacher_top_actions(teacher_dist, k=min(3, args.top_k))
        ],
        "teacher_distribution": [item.to_record() for item in teacher_dist],
        "rationales_for_logging": teacher_rationales_for_logging(teacher_dist),
        "reference_next_action": dict(reference),
        "dataset_name": args.output.stem,
        "teacher_prompt_version": "mind2web_summary_stepb_v1",
    }
    if args.keep_text:
        record.update(
            {
                "observation": payload["observation"],
                "observation_summary": payload.get("observation_summary"),
                "goal": payload["goal"],
                "teacher_input_payload": dataclass_to_plain(payload),
                "teacher_prompt_payload": {
                    "goal": payload["goal"],
                    "current_summary": payload.get("observation_summary"),
                    "prior_summary_events": payload.get("prior_summary_events", []),
                    "summary_diffs": payload.get("summary_diffs", []),
                    "reference_next_action": dict(reference),
                    "observation_stats": payload.get("observation_stats", {}),
                },
                "event_stream_text": build_teacher_event_context(payload),
            }
        )
    return record


def save_output(path: Path, records: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "preset": args.preset,
        "model": resolve_api_config(args)["model"],
        "base_url": resolve_api_config(args)["base_url"],
        "top_k": args.top_k,
        "num_records": len(records),
        "dataset_name": path.stem,
        "teacher_prompt_version": "mind2web_summary_stepb_v1",
        "planner_feature_annotator": "phi",
        "phi_backend": args.phi_backend,
        "phi_api_base": args.phi_api_base,
        "phi_model_name": args.phi_model_name,
        "contains_api_key": False,
    }
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save({"distill_records": list(records), "metadata": metadata}, tmp_path)
    tmp_path.replace(path)


def record_to_jsonable(record: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    for key, value in record.items():
        if torch is not None and torch.is_tensor(value):
            out[key] = value.detach().cpu().tolist()
        else:
            out[key] = dataclass_to_plain(value)
    return out


def append_jsonl(path: Optional[Path], records: Sequence[Mapping[str, Any]]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record_to_jsonable(record), ensure_ascii=False) + "\n")


def load_existing_output(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(f"torch is required to resume from {path}") from exc
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    if isinstance(obj, Mapping):
        return list(obj.get("distill_records", obj.get("records", [])))
    if isinstance(obj, list):
        return list(obj)
    return []


def expand_payloads(raw_records: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    for rec_idx, traj in enumerate(raw_records):
        if not isinstance(traj, Mapping):
            continue
        steps = list(traj.get("steps") or [])
        max_steps = len(steps) if args.max_steps_per_trajectory is None else min(len(steps), args.max_steps_per_trajectory)
        for step_idx in range(0, max_steps, max(1, args.decision_stride)):
            payloads.append(build_mind2web_teacher_payload(traj, step_idx))
    if args.start_index:
        payloads = payloads[args.start_index :]
    if args.limit is not None:
        payloads = payloads[: args.limit]
    return payloads


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    target_vlm_spec = json.loads(args.target_vlm_spec)
    client = build_client(args)

    raw_records = load_json_records(args.input)
    payloads = expand_payloads(raw_records, args)

    output_records: List[Dict[str, Any]] = load_existing_output(args.output) if args.resume else []
    seen_ids = {str(record.get("sample_id")) for record in output_records if record.get("sample_id") is not None}
    pending = [payload for payload in payloads if str(payload.get("sample_id")) not in seen_ids]

    print(
        json.dumps(
            {
                "input_decisions": len(payloads),
                "already_done": len(output_records),
                "pending": len(pending),
                "preset": args.preset,
                "resolved_model": resolve_api_config(args)["model"],
                "resolved_base_url": resolve_api_config(args)["base_url"],
                "planner_feature_annotator": "phi",
                "phi_backend": args.phi_backend,
                "phi_model_name": args.phi_model_name,
                "phi_api_base": args.phi_api_base,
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
            with ThreadPoolExecutor(max_workers=args.api_concurrency, thread_name_prefix="mind2web-teacher") as executor:
                records_iter = executor.map(
                    lambda payload: build_teacher_record(payload, client, target_vlm_spec, args),
                    pending,
                )
                for idx, record in enumerate(records_iter, start=1):
                    output_records.append(record)
                    new_records.append(record)
                    if idx % args.save_every == 0:
                        save_output(args.output, output_records, args)
                        append_jsonl(args.output_jsonl, new_records)
                        new_records = []
                        print(f"saved {len(output_records)} records -> {args.output}")
        else:
            for idx, payload in enumerate(pending, start=1):
                record = build_teacher_record(payload, client, target_vlm_spec, args)
                output_records.append(record)
                new_records.append(record)
                if idx % args.save_every == 0:
                    save_output(args.output, output_records, args)
                    append_jsonl(args.output_jsonl, new_records)
                    new_records = []
                    print(f"saved {len(output_records)} records -> {args.output}")
    finally:
        save_output(args.output, output_records, args)
        append_jsonl(args.output_jsonl, new_records)

    print(f"done: saved {len(output_records)} records -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
