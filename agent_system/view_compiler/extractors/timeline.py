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

"""TemporalTrace extractor.

Presents events in temporal order.  Granularity controls:
  - coarse: merge consecutive events with the same outcome_type
  - medium: preserve structure, keep recent/noisy evidence
  - fine: full temporal sequence, no merging
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from agent_system.view_compiler.view_types import Granularity

from .base import BaseExtractor, IntermediateStruct


class TemporalTraceExtractor(BaseExtractor):
    """SortByTime → ordered event list targeted at temporal patterns."""

    view_type = "temporal_trace"

    def _is_mind2web_event(self, ev: Any) -> bool:
        dataset = str(self._safe_get(ev, "dataset", "") or "").strip().lower()
        return dataset == "mind2web"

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
                summary={"event_count": 0, "merged_count": 0},
            )

        # Build sorted event records
        records: List[Dict[str, Any]] = []
        last_new_value_by_key: Dict[str, Any] = {}
        for i, ev in enumerate(events):
            step = self._event_step(ev, i)
            rec = {
                "step": step,
                "image_step": step,
                "time": self._safe_get(ev, "time", float(i)),
                "entity": self._safe_get(ev, "entity", "unknown"),
                "act_type": self._safe_str(self._safe_get(ev, "act_type", "")),
                "action_label": self._safe_str(
                    self._safe_get(ev, "action_label", self._safe_get(ev, "raw_action", ""))
                ),
                "outcome_type": self._safe_str(self._safe_get(ev, "outcome_type", "")),
                "delta_keys": [],
                "tags": self._safe_get(ev, "tags", []),
            }
            # Extract delta keys for TemporalTrace display only.
            # Repeated new_value for the same key is hidden here, but the
            # underlying delta_s remains unchanged for other views.
            delta_s = self._safe_get(ev, "delta_s", [])
            is_mind2web_event = self._is_mind2web_event(ev)
            existing_outcome = rec["outcome_type"]
            if not delta_s:
                # Preserve hard EXCEPTION from annotator (e.g. env "invalid action" feedback)
                if existing_outcome == "exception":
                    pass
                else:
                    rec["outcome_type"] = "state_update" if is_mind2web_event else "no_observed_change"
            else:
                for sd in delta_s:
                    key = self._safe_get(sd, "key", "")
                    if not key:
                        continue
                    display_key = self._display_delta_key(
                        key,
                        rec["entity"],
                    )
                    if not display_key:
                        continue
                    new_value = self._safe_get(sd, "new_value", None)
                    if new_value is not None:
                        key_text = str(key)
                        prev_value = last_new_value_by_key.get(key_text)
                        last_new_value_by_key[key_text] = new_value
                        if prev_value == new_value:
                            continue
                    if new_value is not None:
                        rec["delta_keys"].append(
                            f"{display_key}->{new_value}"
                        )
                    else:
                        rec["delta_keys"].append(display_key)
                if not rec["delta_keys"]:
                    if existing_outcome != "exception":
                        rec["outcome_type"] = "state_update" if is_mind2web_event else "no_observed_change"
                else:
                    rec["outcome_type"] = "state_update"
            records.append(rec)
        original_records = list(records)
        max_step = max((r["step"] for r in original_records), default=-1)
        recent_cutoff = max(0, max_step - 3)

        highlights: List[int] = []
        summary = {"event_count": len(events), "merged_count": 0}

        if granularity == Granularity.COARSE:
            # Merge consecutive events with the same outcome_type
            records, merged = self._coarse_merge_preserve_recent(records, recent_cutoff)
            summary["merged_count"] = merged
        elif granularity == Granularity.MEDIUM:
            # Keep events with changes or non-success outcomes
            filtered_records = [
                r for r in records
                if r["step"] >= recent_cutoff or r["delta_keys"] or "no_observed_change" not in r["outcome_type"]
            ]
            if filtered_records:
                records = filtered_records
            else:
                records = original_records[-min(6, len(original_records)):]
                summary["fallback_recent_successes"] = len(records)
            # Mark turning points
            highlights = self._find_turning_points(records)

        # Fine: no modification
        if granularity != Granularity.COARSE:
            # Highlight first and last event
            if records:
                highlights = list(set(highlights + [0, len(records) - 1]))

        labels: List[str] = []
        if records:
            labels.append(f"{len(records)} events")
        if highlights:
            labels.append(f"{len(highlights)} highlights")

        return IntermediateStruct(
            view_type=self.view_type,
            entries=records,
            summary=summary,
            labels=labels,
            highlights=highlights,
        )

    @staticmethod
    def _coarse_merge(records: List[Dict]) -> tuple:
        """Merge consecutive events sharing the same outcome_type."""
        if not records:
            return records, 0
        merged = []
        current = dict(records[0])
        merge_count = 0
        for rec in records[1:]:
            if rec["outcome_type"] == current["outcome_type"] and rec["entity"] == current["entity"]:
                merge_count += 1
                current["step"] = f"{current['step']}-{rec['step']}"
                current["image_step"] = rec["image_step"]
                current["delta_keys"].extend(rec["delta_keys"])
                current["delta_keys"] = list(set(current["delta_keys"]))
                # Update time to latest
                current["time"] = rec["time"]
            else:
                merged.append(current)
                current = dict(rec)
        merged.append(current)
        return merged, merge_count

    @classmethod
    def _coarse_merge_preserve_recent(cls, records: List[Dict], recent_cutoff: int) -> tuple:
        if not records:
            return records, 0
        older = [r for r in records if r.get("step", 0) < recent_cutoff]
        recent = [r for r in records if r.get("step", 0) >= recent_cutoff]
        merged_older, merged = cls._coarse_merge(older)
        return merged_older + recent, merged

    @staticmethod
    def _find_turning_points(records: List[Dict]) -> List[int]:
        """Identify indices where the outcome pattern changes."""
        if len(records) < 2:
            return []
        turning = []
        for i in range(1, len(records)):
            prev_out = records[i - 1].get("outcome_type", "")
            curr_out = records[i].get("outcome_type", "")
            if prev_out != curr_out:
                turning.append(i)
            # Multi-delta or failure-like events are more informative than the
            # common single-delta Mind2Web interaction step.
            if len(records[i].get("delta_keys", [])) > 1:
                turning.append(i)
            if "exception" in curr_out:
                turning.append(i)
        return sorted(set(turning))
