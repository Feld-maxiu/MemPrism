# Copyright 2026 MemCompiler Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Event stream container (Section 2.2).

The event stream E = {e_1, e_2, ..., e_T} is the **sole source of truth** for
agent interaction history.  It stores atomic events in time order WITHOUT
pre-imposing any relational structure (causal chains, state tables, etc.).
Relational views are compiled on-demand by the view compiler (Section 2.4–2.5).
"""

from __future__ import annotations

import re
import time as _time
from typing import (
    Any, Callable, Dict, Iterator, List, Optional, Set, Tuple, Union,
)

from .events import (
    OutcomeType,
    RawEvent,
    StructuredEvent,
)


# ---------------------------------------------------------------------------
# Scope filter  (Section 2.3: σ : E_{≤t} → E_σ)
# ---------------------------------------------------------------------------

class ScopeFilter:
    """Composable filter over an event stream (σ in Section 2.3).

    Parameters
    ----------
    time_window : int or None
        Number of *most recent* steps to keep (``None`` or ``-1`` → all).
    entity : str or None
        If set, keep only events whose ``StructuredEvent.entity`` matches.
    outcome_types : set of OutcomeType or None
        If set, keep only events matching one of the given outcome types.
    act_types : set of str or None
        If set, keep only events matching one of the given action types.
    has_delta : bool or None
        If True, keep only events with observable state changes (Δs_t ≠ ∅).
        If False, keep only events without state changes.  If None, ignore.
    tags_include : set of str or None
        Keep events that have **all** of these tags.
    tags_exclude : set of str or None
        Exclude events that have **any** of these tags.
    custom_fn : callable or None
        Arbitrary predicate ``(RawEvent, StructuredEvent) -> bool``.
    """

    def __init__(
        self,
        time_window: Optional[int] = None,
        entity: Optional[str] = None,
        outcome_types: Optional[Set[OutcomeType]] = None,
        act_types: Optional[Set[str]] = None,
        has_delta: Optional[bool] = None,
        tags_include: Optional[Set[str]] = None,
        tags_exclude: Optional[Set[str]] = None,
        custom_fn: Optional[Callable[[RawEvent, Optional[StructuredEvent]], bool]] = None,
    ):
        self.time_window = time_window if time_window and time_window > 0 else None
        self.entity = entity
        self.outcome_types = set(outcome_types or [])
        self.act_types = set(act_types) if act_types else set()
        self.has_delta = has_delta
        self.tags_include = tags_include or set()
        self.tags_exclude = tags_exclude or set()
        self.custom_fn = custom_fn

    def apply(
        self,
        stream: "EventStream",
        env_idx: int = 0,
    ) -> "EventStream":
        """Return a *new* EventStream containing only matching events for *env_idx*."""
        raw_events, structured_events = stream.get_env_stream(env_idx)
        filtered = EventStream(batch_size=1)

        # Determine slice range from time_window (most recent N steps)
        total = len(raw_events)
        start = 0
        if self.time_window is not None and self.time_window < total:
            start = total - self.time_window

        for i in range(start, total):
            re = raw_events[i]
            se = structured_events[i] if i < len(structured_events) else None
            if self._accept(re, se):
                filtered._append_preserved(re, se, env_idx=0)

        return filtered

    def _accept(self, re: RawEvent, se: Optional[StructuredEvent]) -> bool:
        # Custom predicate has highest priority
        if self.custom_fn is not None:
            if not self.custom_fn(re, se):
                return False

        if se is None:
            # No structured counterpart → keep by default (conservative)
            return True

        if self.entity is not None and se.entity != self.entity:
            return False

        if self.outcome_types and se.outcome_type not in self.outcome_types:
            return False

        if self.act_types and se.act_type not in self.act_types:
            return False

        if self.has_delta is not None:
            event_has_delta = len(se.delta_s) > 0
            if event_has_delta != self.has_delta:
                return False

        se_tags = set(se.tags)
        if self.tags_include and not self.tags_include.issubset(se_tags):
            return False

        if self.tags_exclude and self.tags_exclude.intersection(se_tags):
            return False

        return True


# ===========================================================================
# EventStream
# ===========================================================================

class EventStream:
    """Time-ordered sequence of atomic interaction events (Section 2.2).

    Design invariants (Section 2.1):
      1. The stream is the **single source of truth** – any optical view can be
         re-compiled from it at any time.
      2. Views produced by the compiler are **not** written back into the
         stream.  A wrong view choice does not corrupt the underlying data.

    The stream supports a "dual-track" storage model:
      - ``_raw`` : list of ``RawEvent`` (always populated).
      - ``_structured`` : parallel list of ``StructuredEvent`` or None,
        filled lazily by the annotator φ.

    Parameters
    ----------
    batch_size : int
        Number of parallel environments.  Creates *batch_size* independent
        per-environment streams internally.
    """

    # ------------------------------------------------------------------
    def __init__(self, batch_size: int = 1):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self._batch_size = batch_size
        self.reset()

    # ------------------------------------------------------------------
    #  Persistence helpers
    # ------------------------------------------------------------------

    def reset(self):
        """Clear all events for all environments."""
        self._raw: List[List[RawEvent]] = [[] for _ in range(self._batch_size)]
        self._structured: List[List[Optional[StructuredEvent]]] = [
            [] for _ in range(self._batch_size)
        ]
        self._step_counts: List[int] = [0] * self._batch_size
        self._repeat_counts: List[Dict[Tuple[str, str], int]] = [
            {} for _ in range(self._batch_size)
        ]
        self._state_memory: List[Dict[str, Any]] = [
            {} for _ in range(self._batch_size)
        ]

    # ------------------------------------------------------------------
    #  Properties
    # ------------------------------------------------------------------

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def total_steps(self) -> int:
        """Sum of steps across all environments."""
        return sum(self._step_counts)

    def steps_for(self, env_idx: int) -> int:
        """Number of steps recorded for environment *env_idx*."""
        return self._step_counts[env_idx]

    # ------------------------------------------------------------------
    #  Append  (called by environment manager after each env step)
    # ------------------------------------------------------------------

    def _append_preserved(
        self,
        raw: RawEvent,
        structured: Optional[StructuredEvent],
        env_idx: int = 0,
    ) -> None:
        """Append an existing event without revalidating or mutating it.

        Scope-filtered streams are read-only snapshots of an existing history.
        Replaying their events through ``append`` would reconcile deltas again
        and mutate the source ``StructuredEvent``, violating the EventStream
        source-of-truth invariant.
        """
        self._raw[env_idx].append(raw)
        self._structured[env_idx].append(structured)
        self._step_counts[env_idx] += 1
        if structured is not None:
            for delta in structured.delta_s:
                key = str(getattr(delta, "key", "") or "").strip()
                if key:
                    self._state_memory[env_idx][key] = getattr(
                        delta, "new_value", None
                    )

    def append(
        self,
        raw: RawEvent,
        structured: Optional[StructuredEvent] = None,
        env_idx: int = 0,
        track_repeats: bool = True,
    ):
        """Record a new event at the end of environment *env_idx*'s stream.

        Parameters
        ----------
        raw : RawEvent
            The raw (ground-truth) event.
        structured : StructuredEvent or None
            Pre-computed structured description.  If ``None`` the annotator
            can fill it later (lazy annotation).
        env_idx : int
            Which parallel environment this event belongs to.
        """
        if env_idx < 0 or env_idx >= self._batch_size:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self._batch_size})")

        # Ensure timestamp exists
        if raw.m_t.get("timestamp", -1) < 0:
            raw.m_t["timestamp"] = _time.time()

        if structured is not None:
            validated_deltas, has_change = self._validate_deltas(structured, raw, env_idx)
            structured.delta_s = validated_deltas
            preserve_state_update = (
                str(raw.m_t.get("dataset", "")).lower() == "mind2web"
                and structured.outcome_type == OutcomeType.STATE_UPDATE
            )
            if structured.outcome_type != OutcomeType.EXCEPTION and not preserve_state_update:
                structured.outcome_type = (
                    OutcomeType.STATE_UPDATE if has_change
                    else OutcomeType.NO_OBSERVED_CHANGE
                )

        if structured is not None and track_repeats:
            action_key, object_key = self._action_object_key(structured, raw)
            if action_key and object_key:
                repeat_key = (action_key, object_key)
                seen_count = self._repeat_counts[env_idx].get(repeat_key, 0)
                structured.repeat_count = seen_count + 1
                task_entities = raw.m_t.get("task_entities", []) if raw is not None else []
                if isinstance(task_entities, list):
                    structured.task_entities = [str(x).strip() for x in task_entities if str(x).strip()]
                result = str(raw.y_t) if raw is not None and raw.y_t is not None else ""
                structured.refresh_tags(result=result)
                self._repeat_counts[env_idx][repeat_key] = seen_count + 1

        self._raw[env_idx].append(raw)
        self._structured[env_idx].append(structured)
        self._step_counts[env_idx] += 1

    @staticmethod
    def _normalize_repeat_part(value: Any) -> str:
        if value is None:
            return "unknown"
        name = getattr(value, "name", None)
        text = name if name else str(value)
        text = text.replace("ActionType.", "").replace("OutcomeType.", "")
        return " ".join(text.lower().strip().split()) or "unknown"

    @classmethod
    def _action_object_key(cls, structured: StructuredEvent, raw: Optional[RawEvent] = None) -> Tuple[str, str]:
        """Return (normalized_action, normalized_object) for repeat counting."""
        action_text = getattr(structured, "raw_action", None) or getattr(structured, "action_label", None)
        if not action_text and raw is not None:
            action_text = raw.a_t
        action_text = cls._normalize_repeat_part(action_text)

        verb_match = re.match(r"^(\w+)", action_text)
        action_key = verb_match.group(1) if verb_match else action_text

        object_key = ""
        for pattern in (
            r"^(?:go\s+to|goto|move\s+to|examine|inspect|take|pick\s+up|open|close|look\s+at|use|toggle|move|put|place)\s+(?:the\s+)?([a-z]+(?:\s+\d+)?)\b",
            r"\b(?:from|in|on|with|to)\s+(?:the\s+)?([a-z]+(?:\s+\d+)?)\b",
        ):
            match = re.search(pattern, action_text, re.IGNORECASE)
            if match:
                object_key = cls._normalize_repeat_part(match.group(1))
                break
        if not object_key:
            object_key = cls._normalize_repeat_part(getattr(structured, "entity", None))

        return action_key, object_key

    def _validate_deltas(self, structured: StructuredEvent, raw: RawEvent, env_idx: int) -> Tuple[List[Any], bool]:
        validated = []
        has_change = False
        state_memory = self._state_memory[env_idx]
        for sd in getattr(structured, "delta_s", []) or []:
            key = str(getattr(sd, "key", "") or "").strip()
            if not key:
                continue
            new_value = getattr(sd, "new_value", None)
            if str(new_value).strip().lower() == "unknown":
                continue
            last_value = state_memory.get(key)
            if last_value is None or last_value != new_value:
                has_change = True
            validated.append(sd)
            state_memory[key] = new_value
        return validated, has_change

    def append_batch(
        self,
        raw_batch: List[RawEvent],
        structured_batch: Optional[List[Optional[StructuredEvent]]] = None,
    ):
        """Append one event per environment (batched store)."""
        if len(raw_batch) != self._batch_size:
            raise ValueError(
                f"raw_batch length {len(raw_batch)} != batch_size {self._batch_size}"
            )
        if structured_batch is None:
            structured_batch = [None] * self._batch_size
        for env_idx, (raw, se) in enumerate(zip(raw_batch, structured_batch)):
            self.append(raw, se, env_idx=env_idx)

    # ------------------------------------------------------------------
    #  Storage as dict  (compatible with existing BaseMemory.store API)
    # ------------------------------------------------------------------

    def store(
        self,
        record: Dict[str, List[Any]],
        annotator: Optional[Callable] = None,
        env_indices: Optional[List[int]] = None,
    ):
        """Store one step for each environment from a batched dict.

        This mirrors the existing ``SimpleMemory.store()`` signature so that
        environment managers can adopt ``EventStream`` with minimal changes.

        Parameters
        ----------
        record : Dict[str, List[Any]]
            Keys should include ``o_t``, ``a_t``, ``y_t``, and optionally
            ``r_t``, ``m_t``.  Values are lists of length *batch_size* (or a
            subset specified by *env_indices*).
        annotator : callable, optional
            The event annotation function φ.  When provided, structured events
            are computed eagerly; otherwise they remain ``None``.
        env_indices : list of int, optional
            Which environment indices the values correspond to.  Defaults to
            ``range(batch_size)``.
        """
        keys = list(record.keys())
        if env_indices is None:
            env_indices = list(range(self._batch_size))

        for i, env_idx in enumerate(env_indices):
            if annotator is not None and hasattr(annotator, 'set_delta_key_history'):
                annotator.set_delta_key_history(self.get_key_set(env_idx))
            raw = RawEvent(
                o_t=record.get("o_t", [None] * self._batch_size)[i],
                a_t=record.get("a_t", [None] * self._batch_size)[i],
                y_t=record.get("y_t", [None] * self._batch_size)[i],
                r_t=record.get("r_t", [None] * self._batch_size)[i],
                m_t=record.get("m_t", [{}] * self._batch_size)[i] or {},
            )
            se = annotator(raw) if annotator else None
            self.append(raw, se, env_idx=env_idx)

    # ------------------------------------------------------------------
    #  Random access
    # ------------------------------------------------------------------

    def get_raw(self, env_idx: int, step: int) -> RawEvent:
        return self._raw[env_idx][step]

    def get_structured(self, env_idx: int, step: int) -> Optional[StructuredEvent]:
        return self._structured[env_idx][step]

    def get_env_stream(self, env_idx: int) -> Tuple[List[RawEvent], List[Optional[StructuredEvent]]]:
        """Return (raw_list, structured_list) for a single environment."""
        return self._raw[env_idx], self._structured[env_idx]

    def snapshot(self, env_idx: int = 0) -> Tuple[List[RawEvent], List[Optional[StructuredEvent]]]:
        """Convenience alias for ``get_env_stream`` (single-env default)."""
        return self.get_env_stream(env_idx)

    def get_key_set(self, env_idx: int = 0) -> set:
        """返回当前已追踪的所有 delta key，供 prompt 注入使用。"""
        return set(self._state_memory[env_idx].keys())

    # ------------------------------------------------------------------
    #  Range queries
    # ------------------------------------------------------------------

    def window(
        self,
        env_idx: int,
        last_n: int,
        structured_only: bool = False,
    ) -> List[Union[RawEvent, StructuredEvent]]:
        """Return the *last_n* events for environment *env_idx*.

        Parameters
        ----------
        env_idx : int
        last_n : int
            Number of most recent steps.  ``-1`` or ``None`` → all.
        structured_only : bool
            If True return ``StructuredEvent`` items, falling back to
            ``RawEvent`` when structured is not yet computed.
        """
        raw = self._raw[env_idx]
        se_list = self._structured[env_idx]
        n = len(raw)
        if last_n is None or last_n < 0 or last_n >= n:
            start = 0
        else:
            start = n - last_n

        if structured_only:
            return [
                se_list[i] if se_list[i] is not None else raw[i]
                for i in range(start, n)
            ]
        return raw[start:n]

    def apply_filter(
        self,
        scope: ScopeFilter,
        env_idx: int = 0,
    ) -> Tuple[List[RawEvent], List[Optional[StructuredEvent]]]:
        """Apply a ``ScopeFilter`` and return the matching (raw, structured)
        pair for environment *env_idx*."""
        raw_all, se_all = self._raw[env_idx], self._structured[env_idx]
        n = len(raw_all)
        start = 0
        if scope.time_window is not None and scope.time_window < n:
            start = n - scope.time_window

        out_raw, out_se = [], []
        for i in range(start, n):
            if scope._accept(raw_all[i], se_all[i]):
                out_raw.append(raw_all[i])
                out_se.append(se_all[i])
        return out_raw, out_se

    # ------------------------------------------------------------------
    #  Annotation  (lazy / batch annotation)
    # ------------------------------------------------------------------

    def annotate_env(
        self,
        env_idx: int,
        annotator: Callable[[RawEvent], StructuredEvent],
        force: bool = False,
    ):
        """Run φ over all un-annotated events in environment *env_idx*.

        Parameters
        ----------
        annotator : RawEvent → StructuredEvent
        force : bool
            If True, re-annotate even events that already have a structured
            counterpart.
        """
        for i in range(len(self._raw[env_idx])):
            if force or self._structured[env_idx][i] is None:
                self._structured[env_idx][i] = annotator(self._raw[env_idx][i])

    def annotate_all(
        self,
        annotator: Callable[[RawEvent], StructuredEvent],
        force: bool = False,
    ):
        """Run φ over all environments."""
        for env_idx in range(self._batch_size):
            self.annotate_env(env_idx, annotator, force)

    # ------------------------------------------------------------------
    #  Iterator interface
    # ------------------------------------------------------------------

    def __iter__(self) -> Iterator[RawEvent]:
        """Iterate over raw events of environment 0 (convenience)."""
        return iter(self._raw[0])

    def __len__(self) -> int:
        return sum(self._step_counts)

    def __getitem__(self, env_idx: int) -> List[RawEvent]:
        """Access raw event list for environment *env_idx*."""
        return self._raw[env_idx]

    def __repr__(self) -> str:
        steps = ", ".join(str(s) for s in self._step_counts)
        return f"EventStream(batch={self._batch_size}, steps=[{steps}])"
