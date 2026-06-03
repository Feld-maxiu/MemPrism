# Copyright 2026 MemCompiler Team
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""ActionEffect extractor.

Groups events by (action_type, entity) and records each attempt in order.
"""

from __future__ import annotations

from collections import OrderedDict
import re
from typing import Any, Dict, List, Optional, Tuple

from agent_system.view_compiler.view_types import Granularity

from .base import BaseExtractor, IntermediateStruct


class ActionEffectExtractor(BaseExtractor):
    """Group attempts by action category and entity."""

    view_type = "action_effect"

    _ACTION_GROUP_ALIASES = {
        "gotolocation": "go",
        "goto": "go",
        "go": "go",
        "pickupobject": "pick",
        "pickup": "pick",
        "pick": "pick",
        "putobject": "put",
        "place": "put",
        "put": "put",
        "openobject": "open",
        "open": "open",
        "closeobject": "close",
        "close": "close",
        "cleanobject": "clean",
        "clean": "clean",
        "heatobject": "heat",
        "heat": "heat",
        "coolobject": "cool",
        "cool": "cool",
        "toggleobjecton": "toggle",
        "toggleobjectoff": "toggle",
        "toggle": "toggle",
        "look": "look",
        "inspect": "inspect",
        "examine": "inspect",
    }

    @classmethod
    def _normalize_action_group(cls, action_label: str, fallback: str) -> str:
        text = str(action_label or "").strip()
        if not text:
            return fallback

        token = text.split()[0]
        token = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", token)
        token = re.sub(r"[^a-zA-Z0-9]+", " ", token).strip().split()
        key = token[0].lower() if token else fallback
        return cls._ACTION_GROUP_ALIASES.get(key, key or fallback)

    @classmethod
    def _resolve_effect_ref(cls, key: Any, fallback_entity: str) -> Dict[str, str]:
        raw_key = cls._safe_str(key).strip()
        fallback = str(fallback_entity or "").strip() or "global"

        if not raw_key:
            entity = fallback if fallback != "unknown" else "global"
            attribute = "state"
        elif "." in raw_key and ":" not in raw_key:
            entity, attribute = raw_key.rsplit(".", 1)
            entity = entity.strip() or fallback
            attribute = attribute.strip() or "state"
        elif ":" in raw_key:
            left, right = [part.strip() for part in raw_key.split(":", 1)]
            if left in {"place", "placed"} and right:
                entity, attribute = right, "location"
            elif left in {"held", "holding"} and right:
                entity, attribute = right, "held_state"
            elif left in {"state", "status"} and right:
                entity, attribute = right, "state"
            elif left in {"agent", "global"} and right:
                entity, attribute = left, right
            else:
                entity = left or fallback
                attribute = right or "state"
        else:
            normalized = raw_key.lower()
            if normalized in {"current_location", "location"}:
                entity, attribute = "agent", "location"
            elif normalized in {"held_object", "held_state", "inventory"}:
                entity, attribute = "agent", raw_key
            else:
                entity = fallback if fallback != "unknown" else "global"
                attribute = raw_key

        path = f"{entity}.{attribute}" if entity and entity != "global" else attribute
        return {
            "entity": entity,
            "attribute": attribute,
            "path": path,
        }

    def extract(
        self,
        events: List[Any],
        granularity: Granularity,
        observation: Optional[str] = None,
        task_goal: Optional[str] = None,
    ) -> IntermediateStruct:
        if not events:
            return IntermediateStruct(
                view_type=self.view_type,
                summary={"group_count": 0, "attempt_count": 0, "exception_count": 0},
            )

        groups: "OrderedDict[Tuple[str, str], Dict[str, Any]]" = OrderedDict()
        exception_count = 0
        last_observed_values: Dict[str, Any] = {}

        for i, ev in enumerate(events):
            step = self._event_step(ev, i)
            action_type = self._safe_str(self._safe_get(ev, "act_type", "other"))
            entity = self._safe_get(ev, "entity", "unknown")
            outcome = self._safe_str(self._safe_get(ev, "outcome_type", ""))
            tags = self._safe_get(ev, "tags", [])
            action_label = self._safe_str(
                self._safe_get(ev, "action_label", self._safe_get(ev, "raw_action", ""))
            )
            delta_s = self._safe_get(ev, "delta_s", []) or []
            action_group = self._normalize_action_group(action_label, action_type or "other")

            consequence_parts: List[str] = []
            effects: List[Dict[str, Any]] = []
            comparable_effect_count = 0
            observed_change_count = 0
            if delta_s:
                for sd in delta_s:
                    key = self._safe_get(sd, "key", "")
                    old_val = self._safe_get(sd, "old_value", None)
                    new_val = self._safe_get(sd, "new_value", None)
                    effect_ref = self._resolve_effect_ref(key, str(entity))
                    display_path = effect_ref["path"]
                    previous_new_value = last_observed_values.get(display_path)
                    comparable = new_val not in (None, "")
                    observed_change = True
                    if comparable:
                        comparable_effect_count += 1
                        observed_change = previous_new_value != new_val
                        if observed_change:
                            observed_change_count += 1
                        last_observed_values[display_path] = new_val
                    effects.append({
                        **effect_ref,
                        "key": self._safe_str(key),
                        "old_value": old_val,
                        "new_value": new_val,
                        "previous_new_value": previous_new_value,
                        "comparable": comparable,
                        "observed_change": observed_change,
                    })
                    if key:
                        if new_val not in (None, ""):
                            consequence_parts.append(f"{display_path}={new_val}")
                        else:
                            consequence_parts.append(display_path)
                consequence = "; ".join(consequence_parts) if consequence_parts else outcome

                repeated_observation = (
                    bool(effects)
                    and comparable_effect_count > 0
                    and observed_change_count == 0
                    and "exception" not in outcome
                )
                display_outcome = "no_observed_change" if repeated_observation else outcome
            else:
                consequence = outcome
                repeated_observation = False
                display_outcome = "no_observed_change"

            if "exception" in outcome:
                exception_count += 1

            key = (action_group, str(entity))
            if key not in groups:
                groups[key] = {
                    "action_type": action_type,
                    "action_group": action_group,
                    "entity": entity,
                    "first_step": step,
                    "last_step": step,
                    "attempts": [],
                }
            group = groups[key]
            attempt_no = len(group["attempts"]) + 1
            group["last_step"] = step
            group["attempts"].append({
                "attempt": attempt_no,
                "step": step,
                "time": self._safe_get(ev, "time", float(i)),
                "action": action_label or action_type,
                "action_group": action_group,
                "outcome": outcome,
                "display_outcome": display_outcome,
                "consequence": consequence,
                "effects": effects,
                "tags": tags,
                "has_delta": bool(delta_s),
                "repeated_observation": repeated_observation,
                "observed_change_count": observed_change_count,
                "comparable_effect_count": comparable_effect_count,
            })

        entries: List[Dict[str, Any]] = []
        for group in groups.values():
            attempts = group["attempts"]
            if granularity == Granularity.COARSE and len(attempts) > 4:
                attempts = attempts[:1] + attempts[-3:]
            elif granularity == Granularity.MEDIUM and len(attempts) > 6:
                attempts = attempts[:2] + attempts[-4:]

            last_attempt = attempts[-1]
            entries.append({
                **group,
                "attempts": attempts,
                "step": group["last_step"],
                "action": last_attempt["action"],
                "outcome": last_attempt["outcome"],
                "display_outcome": last_attempt.get("display_outcome", last_attempt["outcome"]),
                "consequence": last_attempt["consequence"],
                "count": len(group["attempts"]),
                "is_exception": any("exception" in str(a["outcome"]) for a in group["attempts"]),
                "is_no_observed_change": any(
                    str(a.get("display_outcome", a["outcome"])) == "no_observed_change"
                    or "no_observed_change" in str(a["outcome"])
                    for a in group["attempts"]
                ),
                "tags": sorted({tag for a in group["attempts"] for tag in a.get("tags", [])}),
            })

        highlights = [
            i for i, entry in enumerate(entries)
            if entry.get("is_exception") or entry.get("is_no_observed_change")
        ]

        return IntermediateStruct(
            view_type=self.view_type,
            entries=entries,
            summary={
                "group_count": len(entries),
                "attempt_count": sum(len(g["attempts"]) for g in groups.values()),
                "exception_count": exception_count,
            },
            labels=[f"{len(entries)} action-effect groups"],
            highlights=highlights,
        )
