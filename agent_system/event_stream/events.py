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
Event dataclasses for MemCompiler event stream formalization (Section 2.2).

Defines:
  - RawEvent:        e_t = (o_t, a_t, y_t, r_t, m_t)
  - StructuredEvent: ẽ_t = (time, entity, act_type, outcome_type, Δs_t, tags)
  - StateDiff:       single key-level state transition (old → new)
  - Enums for discrete action types and outcome types.
"""

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Outcome type  (Section 2.2: outcome_type)
# V3 uses three mutually exclusive environment-observable outcomes. Success is
# a tag/display signal, not an outcome_type.
# ---------------------------------------------------------------------------

class OutcomeType(Enum):
    EXCEPTION = auto()
    STATE_UPDATE = auto()
    NO_OBSERVED_CHANGE = auto()

    # Read-only compatibility aliases for old records.
    FAILURE = EXCEPTION
    STATE_CHANGE = STATE_UPDATE
    SUCCESS = STATE_UPDATE
    NO_CHANGE = NO_OBSERVED_CHANGE
    UNKNOWN = NO_OBSERVED_CHANGE


# ===========================================================================
# State-diff representation  Δs
# ===========================================================================

@dataclass
class StateDiff:
    """A single key-level state change used to populate StructuredEvent.delta_s.

    Each instance records one observable state transition on a single variable.
    The ``old_value`` may be ``None`` when only the new state is known (e.g.
    ``"+2 lines"``), and ``new_value`` may be ``None`` when only the magnitude
    of change is known.

    Attributes
    ----------
    key : str
        State variable name (e.g. ``"page_url"``, ``"file_content"``).
    old_value : Any
        Value before the step.  ``None`` when not available.
    new_value : Any
        Value after the step.  ``None`` when only a delta magnitude is known.
    """

    key: str
    old_value: Any = None
    new_value: Any = None

    def __str__(self) -> str:
        if self.old_value is not None and self.new_value is not None:
            return f"{self.key}: {self.old_value} -> {self.new_value}"
        if self.new_value is not None:
            return f"{self.key}: {self.new_value}"
        return f"{self.key}: (change detected)"


# ===========================================================================
# Raw Event  –  e_t = (o_t, a_t, y_t, r_t, m_t)
# ===========================================================================

@dataclass
class RawEvent:
    """A single atomic interaction step as recorded from the environment.

    This is the *only* source of truth for agent history.  All views are
    compiled from the event stream and never write back into it (Section 2.1,
    Invariant 1).

    Attributes
    ----------
    o_t : Any
        Observation returned by the environment at step *t*.
    a_t : Any
        Environment action executed at step *t*.
    y_t : Any
        Action result / tool return / environment feedback at step *t*.
    r_t : Optional[float]
        Scalar reward or task signal at step *t*.
    m_t : Dict[str, Any]
        Metadata dictionary containing at least ``timestamp``.
    """

    o_t: Any
    a_t: Any
    y_t: Any
    r_t: Optional[float] = None
    m_t: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.m_t is None:
            self.m_t = {}
        if "timestamp" not in self.m_t:
            self.m_t["timestamp"] = -1.0


# ===========================================================================
# Entity bounding-box  (Phase 1 multimodal)
# ===========================================================================

@dataclass
class EntityBBox:
    """Bounding box of an entity in an observation image (4 vertices).

    Attributes
    ----------
    entity : str
        Entity name, aligned with ``StructuredEvent.entity``.
    x1, y1 : float
        Top-left corner.
    x2, y2 : float
        Top-right corner.
    x3, y3 : float
        Bottom-right corner.
    x4, y4 : float
        Bottom-left corner.
    """

    entity: str
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 0.0
    y2: float = 0.0
    x3: float = 0.0
    y3: float = 0.0
    x4: float = 0.0
    y4: float = 0.0


# ===========================================================================
# Structured Event  –  ẽ_t = (time, entity, act_type, outcome_type, Δs_t, tags)
# ===========================================================================

@dataclass
class StructuredEvent:
    """Lightweight structured description of a single interaction step.

    Produced by the event annotation function φ (Section 2.2).  Used as the
    intermediate representation for view compilation (Section 2.4–2.5).

    Attributes
    ----------
    time : float
        Wall-clock or step-index timestamp.
    entity : str
        Primary object / module involved in this step.
    act_type : str
        Action category (e.g. "click", "navigate", "other").
    outcome_type : OutcomeType
        Discrete outcome category.
    delta_s : List[StateDiff]
        Observable state changes caused by this step.  Each entry is a
        ``StateDiff`` recording a single key-level transition (old → new).
        Empty list when no change is detected.
    tags : List[str]
        Composable index tags for scope filtering.  Automatically derived from
        entity, act_type, outcome_type, and any user-supplied labels.
    repeat_count : int
        How many times the same (action, object) pair has been seen so far.

    Notes
    -----
    The structured event does **not** replace the raw event – it is a cached
    derivation.  If any field is uncertain the view compiler may fall back to
    the original ``RawEvent`` (Section 2.2, last paragraph).
    """

    time: float
    entity: str
    act_type: str = ""
    outcome_type: OutcomeType = OutcomeType.NO_OBSERVED_CHANGE
    delta_s: List[StateDiff] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    repeat_count: int = 0
    display_outcome: str = ""
    task_entities: List[str] = field(default_factory=list)

    # ── multimodal extension (Phase 1) ──────────────────────────
    entities: List[EntityBBox] = field(default_factory=list)
    obs_image: Optional[Any] = field(default=None, repr=False)
    entity_images: Dict[str, Any] = field(default_factory=dict, repr=False)

    def refresh_tags(self, goal: str = "", result: str = "") -> None:
        """Rebuild tags from current fields and final display outcome."""
        tags: set = set()
        tags.add(f"entity:{self.entity}")
        if self.act_type:
            tags.add(f"act:{self.act_type}")
        tags.add(f"outcome:{self.outcome_type.name.lower()}")

        if self.outcome_type == OutcomeType.EXCEPTION:
            tags.add("needs_attention")

        if self.delta_s:
            tags.add("state_mutation")
            tags.add("has_delta")

        if self.act_type in ("fix", "modify"):
            tags.add("state_mutation")

        if self.repeat_count >= 3:
            self.display_outcome = "unproductive_repeat"
            tags.add("unproductive_repeat")
        elif self.display_outcome:
            tags.add(self.display_outcome)

        self.tags = sorted(tags)

    def to_dict(self) -> Dict[str, Any]:
        """Return an audit-safe representation without image payloads."""
        return {
            "time": self.time,
            "entity": self.entity,
            "act_type": self.act_type,
            "outcome_type": self.outcome_type.name.lower(),
            "delta_s": [
                {
                    "key": delta.key,
                    "old_value": delta.old_value,
                    "new_value": delta.new_value,
                }
                for delta in self.delta_s
            ],
            "tags": list(self.tags),
            "repeat_count": self.repeat_count,
            "display_outcome": self.display_outcome,
            "task_entities": list(self.task_entities),
            "entities": [
                {
                    "entity": bbox.entity,
                    "x1": bbox.x1,
                    "y1": bbox.y1,
                    "x2": bbox.x2,
                    "y2": bbox.y2,
                    "x3": bbox.x3,
                    "y3": bbox.y3,
                    "x4": bbox.x4,
                    "y4": bbox.y4,
                }
                for bbox in self.entities
            ],
        }

    def _is_task_entity_relevant(self, text: str) -> bool:
        if not text or not self.task_entities:
            return False
        text_norm = text.lower()
        for entity in self.task_entities:
            entity_norm = str(entity).strip().lower()
            if not entity_norm:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(entity_norm)}(?![a-z0-9])", text_norm):
                return True
        return False
