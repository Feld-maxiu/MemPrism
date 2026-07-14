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

"""EntityState extractor.

Builds entity-centered key -> new_value sequences from accumulated deltas.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

from agent_system.view_compiler.view_types import Granularity

from .base import BaseExtractor, IntermediateStruct


class EntityStateExtractor(BaseExtractor):
    """Δs → key -> new_value sequences for state tracking."""

    view_type = "entity_state"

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
                summary={"key_count": 0, "change_count": 0},
            )

        state_changes: Dict[str, List[Dict]] = defaultdict(list)

        for i, ev in enumerate(events):
            step = self._event_step(ev, i)
            time_val = self._safe_get(ev, "time", float(i))
            event_entity = self._safe_get(ev, "entity", "")
            delta_s = self._safe_get(ev, "delta_s", [])
            if not delta_s:
                continue
            for sd in delta_s:
                raw_key = str(self._safe_get(sd, "key", "")).strip()
                new_val = self._safe_get(sd, "new_value", None)
                if not raw_key:
                    continue
                delta_entity, display_key = self._split_delta_key(
                    raw_key,
                    event_entity,
                )
                key = display_key.lower()
                if not key:
                    continue
                state_changes[key].append({
                    "time": time_val,
                    "step": step,
                    "new": new_val,
                    "entity": delta_entity,
                })

        recent_events = (
            self._compact_event_records(events, limit=4)
            if granularity in (Granularity.COARSE, Granularity.MEDIUM)
            else []
        )

        max_step = max(
            (ch["step"] for changes in state_changes.values() for ch in changes),
            default=-1,
        )
        recent_cutoff = max(0, max_step - 3)

        entries: List[Dict[str, Any]] = []
        shown_key_count = 0

        for key_name, changes in sorted(state_changes.items()):
            sampled = [ch for ch in changes if ch["step"] >= recent_cutoff]
            if not sampled:
                continue
            shown_key_count += 1
            for ch in sampled:
                entries.append({
                    "key": key_name,
                    "new_value": ch["new"],
                    "step": ch["step"],
                    "time": ch["time"],
                    "entity": ch["entity"],
                })

        highlights = [i for i, e in enumerate(entries) if e["new_value"] not in (None, "")]

        labels: List[str] = []
        if shown_key_count:
            labels.append(f"{shown_key_count} keys")

        return IntermediateStruct(
            view_type=self.view_type,
            entries=entries,
            summary={
                "key_count": shown_key_count,
                "change_count": len(entries),
                "recent_event_count": len(recent_events),
                "_recent_events": recent_events,
            },
            labels=labels,
            highlights=highlights,
        )
