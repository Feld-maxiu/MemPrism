# Copyright 2026 MemCompiler Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Canonical reference-next-action helpers for the MemPrism Adapter."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, Optional


CanonicalAction = Dict[str, Optional[str]]

_ACTION_RE = re.compile(
    r"^\s*(?P<action_type>[A-Za-z_][A-Za-z0-9_-]*)"
    r"(?:\s*\[(?P<target>[^\]]*)\])?"
    r"(?:\s*(?:=|:)\s*(?P<value>.*))?\s*$"
)


def normalize_action_field(value: Any) -> Optional[str]:
    """Normalize a canonical action field for symbolic matching."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null"}:
        return None
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        text = text[1:-1]
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text or None


def canonicalize_action(action: Any) -> CanonicalAction:
    """Convert a model or policy action into canonical JSON fields.

    The canonical schema is:
    ``{"action_type": str | None, "target": str | None, "value": str | None}``.
    """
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
                "action_type": normalize_action_field(action_type),
                "target": normalize_action_field(target),
                "value": normalize_action_field(value),
            }
        return {
            "action_type": normalize_action_field(text),
            "target": None,
            "value": None,
        }

    if isinstance(action, dict):
        action_type = (
            action.get("action_type")
            or action.get("type")
            or action.get("name")
            or action.get("verb")
        )
        target = (
            action.get("target")
            or action.get("element")
            or action.get("selector")
            or action.get("object")
        )
        value = action.get("value", action.get("text", action.get("input")))
        return {
            "action_type": normalize_action_field(action_type),
            "target": normalize_action_field(target),
            "value": normalize_action_field(value),
        }

    return {
        "action_type": normalize_action_field(action),
        "target": None,
        "value": None,
    }


def action_match_score(pred_action: Any, reference_next_action: Any) -> float:
    """Score a predicted action against the reference next action.

    Simple symbolic implementation:
    - 1.0: action_type, target, and value all match after normalization
    - 0.5: same action_type and same normalized target
    - 0.25: same action_type only
    - 0.0: otherwise
    """
    pred = canonicalize_action(pred_action)
    ref = canonicalize_action(reference_next_action)

    if pred == ref:
        return 1.0
    if pred["action_type"] is None or pred["action_type"] != ref["action_type"]:
        return 0.0
    if pred["target"] is not None and pred["target"] == ref["target"]:
        return 0.5
    return 0.25


def reference_next_action_from_policy(
    reference_policy_next_action: Callable[..., Any],
    observation: Any,
    goal: Any,
    event_stream: Any,
) -> CanonicalAction:
    """Call a reference task policy and canonicalize its next action."""
    try:
        action = reference_policy_next_action(
            observation=observation,
            goal=goal,
            event_stream=event_stream,
        )
    except TypeError:
        action = reference_policy_next_action(observation, goal, event_stream)
    return canonicalize_action(action)
