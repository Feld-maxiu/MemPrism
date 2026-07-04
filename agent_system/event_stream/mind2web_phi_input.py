from __future__ import annotations

import json
import re
from typing import Any, Dict, Mapping, Optional

from .mind2web_observation_summary import (
    SCHEMA_VERSION,
    diff_mind2web_summaries,
    summarize_mind2web_observation,
)


def _as_mapping(value: Any) -> Dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except Exception:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def _meaningful(value: Any) -> Optional[Any]:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


def summarize_or_passthrough_mind2web_observation(observation: Any) -> Dict[str, Any]:
    parsed = _as_mapping(observation)
    if parsed.get("schema") == SCHEMA_VERSION:
        return parsed
    return summarize_mind2web_observation(observation)


def normalize_mind2web_action(action: Any) -> Dict[str, Any]:
    parsed = _as_mapping(action)
    if parsed:
        op = parsed.get("op") or parsed.get("action_type") or parsed.get("type") or parsed.get("operation")
        target = (
            parsed.get("target")
            or parsed.get("element")
            or parsed.get("candidate")
            or parsed.get("label")
            or parsed.get("ref")
        )
        value = parsed.get("value")
    else:
        text = "" if action is None else str(action)
        match = re.search(r"\b(CLICK|TYPE|SELECT|HOVER|PRESS|NAVIGATE|SCROLL|SUBMIT)\b", text, re.IGNORECASE)
        op = match.group(1) if match else ""
        target = text.strip() or None
        value = None

    op_text = str(op or "OTHER").strip().upper()
    return {
        "op": op_text or "OTHER",
        "target": _stringify_target(target),
        "value": _meaningful(value),
    }


def _stringify_target(target: Any) -> Optional[str]:
    if target is None:
        return None
    if isinstance(target, Mapping):
        parts = [
            target.get("tag"),
            target.get("title"),
            target.get("aria-label"),
            target.get("aria_label"),
            target.get("name"),
            target.get("placeholder"),
            target.get("text"),
            target.get("backend_node_id"),
            target.get("ref"),
        ]
        text = " ".join(str(part).strip() for part in parts if part not in (None, ""))
        return text or None
    text = str(target).strip()
    return text or None


def build_mind2web_phi_event(
    *,
    before_observation: Any,
    action: Any,
    after_observation: Any,
) -> Dict[str, Any]:
    before_summary = summarize_or_passthrough_mind2web_observation(before_observation)
    after_summary = summarize_or_passthrough_mind2web_observation(after_observation)
    return {
        "before_summary": before_summary,
        "action": normalize_mind2web_action(action),
        "after_summary": after_summary,
        "summary_diff": diff_mind2web_summaries(before_summary, after_summary),
    }


def is_mind2web_phi_event(value: Any) -> bool:
    parsed = _as_mapping(value)
    return {"before_summary", "action", "after_summary", "summary_diff"}.issubset(parsed)
