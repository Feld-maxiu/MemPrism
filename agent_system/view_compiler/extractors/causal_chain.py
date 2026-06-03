# Copyright 2026 MemCompiler Team
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""DependencyChain extractor.

Builds an anchor event plus linked previous events.  The extractor does not
claim true causality; it exposes local dependency evidence for the policy.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set

from agent_system.view_compiler.view_types import Granularity

from .base import BaseExtractor, IntermediateStruct


class DependencyChainExtractor(BaseExtractor):
    """Anchor event + linked previous events."""

    view_type = "dependency_chain"

    def extract(
        self,
        events: List[Any],
        granularity: Granularity,
        observation: Optional[str] = None,
        task_goal: Optional[str] = None,
    ) -> IntermediateStruct:
        if not events:
            return IntermediateStruct(view_type=self.view_type, summary={"chain_length": 0})

        max_len = {
            Granularity.COARSE: 3,
            Granularity.MEDIUM: 6,
            Granularity.FINE: 12,
        }[granularity]

        anchor_idx = self._select_anchor(events, task_goal)
        linked_indices = self._linked_previous_indices(events, anchor_idx, max_len - 1)
        chain_indices = sorted(set(linked_indices + [anchor_idx]))

        entries: List[Dict[str, Any]] = []
        for pos, idx in enumerate(chain_indices):
            ev = events[idx]
            delta_keys = self._delta_labels(ev)
            role = "anchor" if idx == anchor_idx else "linked_previous"
            entries.append({
                "chain_pos": pos,
                "role": role,
                "step": self._event_step(ev, idx),
                "time": self._safe_get(ev, "time", float(idx)),
                "entity": self._safe_get(ev, "entity", "unknown"),
                "act_type": self._safe_str(self._safe_get(ev, "act_type", "")),
                "action_label": self._safe_str(
                    self._safe_get(ev, "action_label", self._safe_get(ev, "raw_action", ""))
                ),
                "outcome_type": self._safe_str(self._safe_get(ev, "outcome_type", "")),
                "delta_keys": delta_keys,
                "tags": self._safe_get(ev, "tags", []),
                "is_anchor": idx == anchor_idx,
                "is_origin": idx == anchor_idx,
            })

        highlights = [i for i, entry in enumerate(entries) if entry["role"] == "anchor"]
        anchor_event = events[anchor_idx]
        return IntermediateStruct(
            view_type=self.view_type,
            entries=entries,
            summary={
                "chain_length": len(entries),
                "total_events": len(events),
                "anchor_step": self._event_step(anchor_event, anchor_idx),
                "anchor_entity": self._safe_get(anchor_event, "entity", "unknown"),
            },
            labels=[f"anchor step {self._event_step(anchor_event, anchor_idx)}", f"{len(entries)} linked events"],
            highlights=highlights,
        )

    def _select_anchor(self, events: List[Any], task_goal: Optional[str]) -> int:
        for idx in range(len(events) - 1, -1, -1):
            if "exception" in self._outcome(events[idx]):
                return idx
        for idx in range(len(events) - 1, -1, -1):
            tags = {str(t).lower() for t in self._safe_get(events[idx], "tags", []) or []}
            if "unproductive_repeat" in tags or "no_observed_change" in self._outcome(events[idx]):
                return idx
        terms = self._task_terms(task_goal)
        if terms:
            for idx in range(len(events) - 1, -1, -1):
                text = self._event_text(events[idx])
                if any(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text, re.IGNORECASE) for term in terms):
                    return idx
        return len(events) - 1

    def _linked_previous_indices(self, events: List[Any], anchor_idx: int, limit: int) -> List[int]:
        if limit <= 0:
            return []
        anchor = events[anchor_idx]
        anchor_entity = str(self._safe_get(anchor, "entity", "")).lower()
        anchor_delta_keys = {self._delta_key(sd) for sd in self._safe_get(anchor, "delta_s", []) or []}
        linked: List[int] = []
        seen: Set[int] = set()

        for idx in range(anchor_idx - 1, -1, -1):
            ev = events[idx]
            same_entity = anchor_entity and str(self._safe_get(ev, "entity", "")).lower() == anchor_entity
            shares_delta = bool(anchor_delta_keys.intersection(
                self._delta_key(sd) for sd in self._safe_get(ev, "delta_s", []) or []
            ))
            if same_entity or shares_delta:
                linked.append(idx)
                seen.add(idx)
                if len(linked) >= limit:
                    return linked

        idx = anchor_idx - 1
        while len(linked) < limit and idx >= 0:
            if idx not in seen:
                linked.append(idx)
            idx -= 1
        return linked[:limit]

    def _delta_labels(self, ev: Any) -> List[str]:
        labels: List[str] = []
        for sd in self._safe_get(ev, "delta_s", []) or []:
            key = self._safe_get(sd, "key", "")
            if not key:
                continue
            new_value = self._safe_get(sd, "new_value", None)
            labels.append(f"{key}={new_value}" if new_value not in (None, "") else str(key))
        return labels

    def _outcome(self, ev: Any) -> str:
        return self._safe_str(self._safe_get(ev, "outcome_type", "")).lower()

    def _event_text(self, ev: Any) -> str:
        parts = [
            self._safe_get(ev, "entity", ""),
            self._safe_get(ev, "action_label", ""),
            self._safe_get(ev, "raw_action", ""),
            self._safe_get(ev, "outcome_type", ""),
        ]
        for sd in self._safe_get(ev, "delta_s", []) or []:
            parts.extend([
                self._safe_get(sd, "key", ""),
                self._safe_get(sd, "new_value", ""),
            ])
        return " ".join(str(x).lower() for x in parts if x not in (None, ""))

    @staticmethod
    def _delta_key(sd: Any) -> str:
        key = getattr(sd, "key", "")
        return str(key).split(":", 1)[0].lower()

    @staticmethod
    def _task_terms(task_goal: Optional[str]) -> List[str]:
        if not task_goal:
            return []
        stopwords = {
            "your", "task", "is", "to", "put", "place", "move", "take", "pick",
            "up", "open", "close", "go", "goto", "look", "at", "examine",
            "inspect", "use", "clean", "heat", "cool", "find", "with", "and",
            "then", "in", "into", "on", "onto", "from", "of", "the", "a", "an",
        }
        out: List[str] = []
        for match in re.finditer(r"[a-z]+(?:\s+\d+)?", str(task_goal).lower(), re.IGNORECASE):
            term = " ".join(match.group(0).split())
            if term and term not in stopwords and (len(term) >= 3 or term in {"cd", "tv"}):
                out.append(term)
        return list(dict.fromkeys(out))
