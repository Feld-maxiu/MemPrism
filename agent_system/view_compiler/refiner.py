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
C_ref: Neural refinement module  (Section 2.5, paragraph 3)

Constrained refinement of the intermediate structured object:
  1. Merge redundant entries
  2. Highlight key regions
  3. Generate short descriptive labels

Does NOT alter the relational structure or introduce events outside E_σ.
Temperature is fixed at 0 for deterministic output.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from .extractors.base import IntermediateStruct


# ===========================================================================
# Zero-shot refinement template  (used when no model_fn is provided)
# ===========================================================================

_REFINEMENT_TEMPLATE = """You are a structured data refiner. Given an intermediate
representation of agent interaction events, perform exactly three tasks:

1. MERGE: Identify consecutive entries that are semantically redundant and can be
   combined. Return the list of entry indices (0-based) to merge, grouped by
   consecutive ranges. Example: [[0, 1], [3, 4, 5]].

2. HIGHLIGHT: Identify which entry indices (0-based) are the most critical /
   salient. Return a list of indices. At most 20% of entries.

3. LABELS: Generate 1-3 short descriptive labels (max 50 chars each) summarizing
   the key patterns or findings in this data.

Return ONLY valid JSON in this exact format:
```json
{{
  "merge_ranges": [[0, 1], ...],
  "highlight_indices": [0, 3, ...],
  "labels": ["label1", "label2", ...]
}}
```

DATA:
{data_json}
"""


# ===========================================================================
# C_ref
# ===========================================================================

class EventRefiner:
    """C_ref: Neural refinement of intermediate structured objects.

    Parameters
    ----------
    model_fn : callable or None
        A function ``(prompt: str) -> str`` that invokes the instruction model
        (e.g. qwen-7b).  When None, refinement is a no-op (pass-through).
    """

    def __init__(
        self,
        model_fn: Optional[Callable[[str], str]] = None,
    ):
        self._model_fn = model_fn

    def refine(self, data: IntermediateStruct) -> IntermediateStruct:
        """Apply refinement to an intermediate struct.

        When model_fn is None, returns data unchanged (pass-through mode).
        This allows the compiler to work without a loaded model.
        """
        if self._model_fn is None:
            return data

        # Serialize entries to JSON for the model
        try:
            data_json = json.dumps(data.entries, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return data

        prompt = _REFINEMENT_TEMPLATE.format(data_json=data_json)

        try:
            response = self._model_fn(prompt)
            refinement = self._parse_response(response)
        except Exception:
            # On any error, return original data (fail-safe)
            return data

        return self._apply_refinement(data, refinement)

    @staticmethod
    def _parse_response(response: str) -> Dict[str, Any]:
        """Extract JSON from model response."""
        # Find the first JSON object in the response
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(response[start:end])
        return {}

    @staticmethod
    def _apply_refinement(
        data: IntermediateStruct,
        refinement: Dict[str, Any],
    ) -> IntermediateStruct:
        """Apply parsed refinement to the intermediate struct."""

        # 1. Apply merges
        merge_ranges = refinement.get("merge_ranges", [])
        if merge_ranges and data.entries:
            entries = list(data.entries)
            # Process merges from end to start to preserve indices
            for rng in sorted(merge_ranges, reverse=True):
                if len(rng) < 2:
                    continue
                start_idx = rng[0]
                end_idx = rng[-1]
                if 0 <= start_idx < end_idx < len(entries):
                    # Merge entries [start_idx, end_idx] into start_idx
                    merged = dict(entries[start_idx])
                    merged["merged_from"] = list(range(start_idx, end_idx + 1))
                    merged["merged_count"] = end_idx - start_idx + 1
                    # Extend delta_keys from merged entries
                    all_keys = set(merged.get("delta_keys", []))
                    for j in range(start_idx + 1, end_idx + 1):
                        all_keys.update(entries[j].get("delta_keys", []))
                    merged["delta_keys"] = list(all_keys)
                    # Update step range
                    merged["step"] = f"{entries[start_idx].get('step', '')}-{entries[end_idx].get('step', '')}"
                    # Replace range with merged entry
                    entries[start_idx:end_idx + 1] = [merged]
            data.entries = entries

        # 2. Apply highlights
        highlight_indices = refinement.get("highlight_indices", [])
        if highlight_indices:
            existing = set(data.highlights)
            for idx in highlight_indices:
                if isinstance(idx, int) and 0 <= idx < len(data.entries):
                    existing.add(idx)
            data.highlights = sorted(existing)

        # 3. Apply labels (append, don't replace)
        new_labels = refinement.get("labels", [])
        if new_labels:
            data.labels = data.labels + [l for l in new_labels if l not in data.labels]

        return data


# ===========================================================================
# No-op refiner for fast path when model isn't available
# ===========================================================================

_noop_refiner = EventRefiner(model_fn=None)


def get_noop_refiner() -> EventRefiner:
    """Return a pass-through refiner (no model needed)."""
    return _noop_refiner
