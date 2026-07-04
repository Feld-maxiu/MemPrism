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
Event annotator φ  (Section 2.2, paragraph 3)

φ : RawEvent → StructuredEvent

Converts a raw environment interaction record into a lightweight structured
description.  With no model it runs deterministically from rules.  When a
small instruction model is supplied, the model is used as the primary
schema-constrained extractor and rules validate/fill hard signals.

Key design constraint (Section 2.2):
  "Even if φ makes errors on individual fields, the error does not propagate
   to the raw events – the view compiler C_opt can always fall back to e_t."
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Set

from .events import (
    OutcomeType,
    RawEvent,
    StateDiff,
    StructuredEvent,
)
from .mind2web_phi_input import build_mind2web_phi_event, is_mind2web_phi_event

MIND2WEB_DELTA_KEYS = (
    "page_state",
    "overlay_state",
    "field_value",
    "choice_value",
    "result_state",
    "workflow_state",
)


# ---------------------------------------------------------------------------
# Rule-based classification helpers
# ---------------------------------------------------------------------------

# Action keywords → action type string
_ACTION_RULES: List[tuple] = [
    (r"^\s*(help|inventory)\s*$", "noop"),
    (r"\b(noop|no_op|no-op|wait|idle|do\s+nothing|skip)\b", "noop"),
    (r"\b(stop|finish|terminate|end\s+task|done\b|exit)\b", "terminate"),
    (r"\b(navigate|goto|go\s+to|move\s+to|scroll|back|forward|refresh|visit|open\s+url)\b",
     "navigate"),

    # Retrieve / search / lookup
    (r"\b(search|find|lookup|query|retrieve|fetch|get\b(?!\s+rid)|google|browse|examine|inspect)\b",
     "retrieve"),

    # Submit / confirm / execute
    (r"\b(submit|confirm|execute|run|launch|enter|press\s+enter|apply|save|commit|push|deploy)\b",
     "submit"),

    # Modify / edit / change
    (r"\b(modify|edit|change|update|replace|rewrite|refactor|rename|patch|set|transform)\b",
     "modify"),

    # Fix / repair
    (r"\b(fix|repair|debug|resolve|correct|patch\s+bug|bugfix|hotfix)\b",
     "fix"),

    # Input / type / write
    (r"\b(type|input|write|fill|enter\s+text|key\s+in)\b",
     "input"),

    # Click / pick / toggle (ALFWorld: pick, toggle)
    (r"\b(click|tap|press|select|choose|pick|take|toggle|check|uncheck)\b",
     "click"),

    # ALFWorld specific: open/close containers
    (r"\b(open|close)\s*\[?\d*\]?\s*(?:the\s+)?(?:cabinet|fridge|microwave|sink|drawer)\b",
     "modify"),

    # ALFWorld specific: clean/heat/cool/look/use
    (r"\b(clean|heat|cool|look|use)\s*\[?\d*\]?",
     "modify"),

    # ALFWorld specific: put/place
    (r"\b(put|place)\s*\[?\d*\]?",
     "submit"),
]

# ---------------------------------------------------------------------------
# Entity extraction patterns
# ---------------------------------------------------------------------------

_ENTITY_PATTERNS: List[tuple] = [
    (r"\b(?:examine|inspect|take|pick\s+up|go\s+to|goto|open|close|look(?:\s+at)?|move)\s+(?:the\s+)?([a-z]+(?:\s+\d+)?)(?:\s+(?:from|in|on|with|to)\b|$)",
     r"\1"),
    # ALFWorld bracket-style with object: pick[1] mug 1 from cabinet 1 → "mug 1"
    (r"\b(?:pick|put|clean|heat|cool)\[\d*\]\s+(?:the\s+)?(\w+\s+\d+)(?:\s+(?:from|in|on|with|to)\b|$)",
     r"\1"),
    # ALFWorld bracket-style goto/open/close: goto[1] cabinet 1 → "cabinet 1"
    (r"\b(?:goto|open|close|toggle|look)\[\d*\]\s+(?:the\s+)?(\w+\s+\d+)(?:\s|$)",
     r"\1"),
    # Bracket-style actions: click[desk lamp], search[query], type[text]
    (r"\b(click|tap|press|type|input|search|find|goto|go\s+to|open|select|choose|pick|submit)\[['\"]?([^\[\]]+)['\"]?\]",
     r"\2"),
    # ALFWorld object patterns: "mug 1", "cabinet 1", "countertop 1" in observations
    (r"\b(mug|apple|potato|tomato|lettuce|plate|bowl|book|alarmclock|desklamp|soapbottle|spraybottle|pencil|saltshaker|sponge|fork|knife|cellphone|creditcard|cabinet|countertop|fridge|sinkbasin|microwave|desk|diningtable|shelf)\s+\d+",
     r"\1"),
    # HTML / web elements: button['Submit'], tab['Login']
    (r"(?:button|link|input|textarea|select|div|span|form|tab|page|window)\[['\"]?(\w[\w\s.-]*)['\"]?\]",
     r"\1"),
    # File paths
    (r"(?:file|path|open|edit)\s+['\"]?([/\w.\\-]+\.\w{1,6})['\"]?",
     r"\1"),
    # Object / module references (common in ALFWorld, SWE-bench)
    (r"(?:object|module|class|function|method|entity)\s+['\"]?(\w[\w.-]*)['\"]?",
     r"\1"),
    # Generic id
    (r"\b(id|uid|key)\s*[=:]\s*['\"]?(\S+)['\"]?",
     r"\2"),
]

# ---------------------------------------------------------------------------
# Δs extraction patterns  –  each extractor returns a StateDiff
# ---------------------------------------------------------------------------

_DELTA_PATTERNS: List[tuple] = [
    # "X changed from A to B"
    (r"(\w[\w\s]{2,40}?)\s+(?:changed|updated|transitioned)\s+from\s+(\S+)\s+to\s+(\S+)",
     lambda m: StateDiff(key=m.group(1).strip(), old_value=m.group(2), new_value=m.group(3))),
    # "X: A => B" or "X: A -> B"
    (r"(\w+)\s*[:=]\s*(\S+)\s*(?:=>|->|→)\s*(\S+)",
     lambda m: StateDiff(key=m.group(1), old_value=m.group(2), new_value=m.group(3))),
    # "+N lines", "-N lines"
    (r"([+-]\d+)\s+lines?\s*(?:in|at|of)\s+['\"]?([/\w.\\-]+)['\"]?",
     lambda m: StateDiff(key=f"file:{m.group(2)}", new_value=f"{m.group(1)} lines")),
    # Chinese: "X从 A 变为 B" or "X从 A 变成 B" (e.g. "购物车数量从 0 变为 1")
    (r"([^\s从]{1,30}?)\s*从\s*(\S+)\s*(?:变为|变成|变更为|更新为|修改为)\s*(\S+)",
     lambda m: StateDiff(key=m.group(1).strip(), old_value=m.group(2), new_value=m.group(3))),
]


# ===========================================================================
# EventAnnotator  φ
# ===========================================================================

class EventAnnotator:
    def extract_task_entities(self, task_goal: str) -> List[str]:
        """Extract task-relevant entities from the task goal using the model when available."""
        goal_text = str(task_goal or "").strip()
        if not goal_text:
            return []
        if self._model_fn is None:
            return []
        prompt = (
            "Extract only the task-relevant entities that explicitly appear in the task description. "
            "Return JSON only with schema {\"task_entities\": [\"...\"]}. "
            "Do not add entities that are not literally grounded in the task text.\n"
            f"TASK:\n{goal_text}"
        )
        try:
            response = self._model_fn(prompt)
        except Exception:
            return []
        data = None
        if isinstance(response, Mapping):
            data = response
        elif isinstance(response, str):
            text = response.strip()
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    data = json.loads(text[start:end])
                except json.JSONDecodeError:
                    data = None
        if not isinstance(data, Mapping):
            return []
        entities = data.get("task_entities", [])
        if not isinstance(entities, list):
            return []
        out: List[str] = []
        goal_norm = self._normalize(goal_text)
        for item in entities:
            ent = self._normalize(item)
            if not ent:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(ent)}(?![a-z0-9])", goal_norm):
                out.append(ent)
        return list(dict.fromkeys(out))

    """φ : RawEvent → StructuredEvent.

    With ``model_fn`` this class runs model-first structured annotation and
    validates the result with deterministic rules.  Without ``model_fn`` it
    remains rule-only and fully deterministic.

    Parameters
    ----------
    model_fn : callable, optional
        A small instruction model. It may return ``StructuredEvent``, a dict,
        or a JSON string. Set ``model_input="prompt"`` for a prompt-taking
        wrapper around a text model such as Qwen3-1.7B.
    fallback_threshold : float
        Confidence threshold (0-1) below which the model fallback is invoked
        for a particular field.  Currently used as a placeholder for future
        probabilistic annotators.
    model_first : bool
        If True, validated model fields are primary whenever ``model_fn`` is
        available. If False, rules remain primary and model fields only fill
        defaults.
    model_input : {"raw", "prompt"}
        Controls whether the model callable receives the ``RawEvent`` object or
        a compact JSON-only prompt string.
    """

    def __init__(
        self,
        model_fn: Optional[Callable[[Any], Any]] = None,
        fallback_threshold: float = 0.5,
        model_first: bool = True,
        model_input: str = "raw",
        prompt_profile: str = "default",
        invalid_log_path: Optional[str] = None,
        invalid_log_limit: int = 50,
    ):
        if model_input not in {"raw", "prompt"}:
            raise ValueError("model_input must be either 'raw' or 'prompt'")
        if prompt_profile not in {"default", "mind2web"}:
            raise ValueError("prompt_profile must be either 'default' or 'mind2web'")
        self._model_fn = model_fn
        self._threshold = fallback_threshold
        self._model_first = model_first
        self._model_input = model_input
        self._prompt_profile = prompt_profile
        self._invalid_log_path = invalid_log_path
        self._invalid_log_limit = max(0, int(invalid_log_limit))
        self._invalid_log_count = 0
        self._last_model_response: Any = None
        self._last_model_prompt = ""
        self._delta_key_history: set = set()
        self._stats = {
            "rule_only": 0,
            "model_primary": 0,
            "model_fallback": 0,
            "model_invalid": 0,
            "model_retries": 0,
            "last_model_error": "",
            "total": 0,
        }

    # ------------------------------------------------------------------
    def set_delta_key_history(self, keys: set) -> None:
        """注入当前已维护的 delta key 集合，供 prompt 构建使用。"""
        self._delta_key_history = set(keys)

    # ------------------------------------------------------------------
    def __call__(self, raw: RawEvent) -> StructuredEvent:
        """Annotate a single raw event.

        The annotation pipeline proceeds in two stages:
          1. Rule-based extraction of all fields for validation/fallback.
          2. Optional schema-constrained model extraction. If model-first mode
             is enabled, validated model fields become primary.

        Note: outcome_type is a mutually exclusive V3 category:
        EXCEPTION, STATE_UPDATE, or NO_OBSERVED_CHANGE. Success is a display
        tag derived later from task relevance and repeat logic.
        """
        self._stats["total"] += 1

        # 1) Rule-based extraction
        timestamp = raw.m_t.get("timestamp", time.time())
        entity = self._extract_entity(raw)
        act_type = self._classify_action(raw)
        outcome_type = self._classify_outcome(raw)
        delta_s = self._filter_effective_deltas(raw, self._extract_delta(raw))

        tags = self._generate_tags(entity, act_type, outcome_type, delta_s, raw)

        rule_se = StructuredEvent(
            time=float(timestamp),
            entity=entity,
            act_type=act_type,
            outcome_type=outcome_type,
            delta_s=delta_s,
            tags=tags,
        )

        # 3) Model annotation, validated by rule-derived signals.
        if self._model_fn is None:
            self._stats["rule_only"] += 1
            return self._attach_raw_metadata(rule_se, raw)

        model_se = self._run_model(raw)
        if model_se is None:
            self._stats["model_invalid"] += 1
            error_reason = self._stats.get("last_model_error") or "model returned no usable structured event"
            self._stats["last_model_error"] = error_reason
            self._log_invalid_sample(raw, error_reason)
            return self._attach_raw_metadata(rule_se, raw)

        validated_model = self._validate_model_output(raw, rule_se, model_se)
        if self._model_first:
            self._stats["model_primary"] += 1
            return self._attach_raw_metadata(validated_model, raw)

        self._stats["model_fallback"] += 1
        return self._attach_raw_metadata(self._merge(rule_se, validated_model), raw)

    # ------------------------------------------------------------------
    #  Rule-based classifiers
    # ------------------------------------------------------------------

    def _classify_action(self, raw: RawEvent) -> str:
        """Heuristic action-type classification from the action string."""
        explicit = raw.m_t.get("action_type")
        if explicit not in (None, ""):
            parsed = self._parse_action_type(explicit)
            if parsed != "other":
                return parsed

        text = self._normalize(raw.a_t)
        if not text:
            return "other"

        if raw.m_t.get("is_terminal"):
            return "terminate"
        if raw.m_t.get("is_noop"):
            return "noop"

        for pattern, atype in _ACTION_RULES:
            if re.search(pattern, text, re.IGNORECASE):
                return atype

        # Also check observation if available (e.g. "click on X" in obs)
        obs_text = self._normalize(raw.o_t)
        if obs_text:
            for pattern, atype in _ACTION_RULES:
                if re.search(pattern, obs_text, re.IGNORECASE):
                    return atype

        return "other"

    def _classify_outcome(self, raw: RawEvent) -> OutcomeType:
        """Classify environment-observable outcome before delta reconciliation."""
        if str(raw.m_t.get("dataset", "")).lower() == "mind2web":
            result_text = self._normalize(raw.y_t)
            if re.search(r"\b(exception|traceback|crash|fatal|segfault|abort|killed)\b",
                         result_text, re.IGNORECASE):
                return OutcomeType.EXCEPTION
            return OutcomeType.NO_OBSERVED_CHANGE

        candidates = [
            self._normalize(raw.y_t),
            self._normalize(raw.o_t),
        ]
        text = " ".join(t for t in candidates if t)

        # Explicit exception detection first (strongest signal)
        if re.search(r"\b(exception|traceback|crash|fatal|segfault|abort|killed)\b",
                     text, re.IGNORECASE):
            return OutcomeType.EXCEPTION

        if re.search(r"\b(error|timeout|refused|denied|invalid|not\s+found|404|500)\b",
                     text, re.IGNORECASE):
            return OutcomeType.EXCEPTION

        return OutcomeType.NO_OBSERVED_CHANGE

    def _extract_entity(self, raw: RawEvent) -> str:
        """Extract the primary entity from observation and action text."""
        if raw.m_t.get("is_terminal"):
            return "terminal"
        if raw.m_t.get("is_noop"):
            action_text = self._normalize(raw.a_t)
            return "unknown" if action_text in {"noop", "no_op", "no-op", "wait", "idle", "skip"} else "unknown"
        action_text = self._normalize(raw.a_t)
        if action_text in {"help", "inventory"}:
            return action_text
        if action_text == "look" or action_text.startswith("look "):
            return "environment"

        for key in ("entity_hint", "target", "object_id", "backend_node_id", "node_id"):
            value = raw.m_t.get(key)
            if value not in (None, ""):
                return str(value).strip()[:160] or "unknown"

        action_entity_patterns = [
            r"\b(?:examine|inspect|take|pick\s+up|go\s+to|goto|open|close|look\s+at|move|use|toggle)\s+(?:the\s+)?([a-z]+(?:\s+\d+)?)\b",
            r"\b(?:from|in|on|with|to)\s+(?:the\s+)?([a-z]+(?:\s+\d+)?)\b",
        ]
        for pattern in action_entity_patterns:
            match = re.search(pattern, action_text, re.IGNORECASE)
            if match:
                entity = match.group(1).strip()
                if entity:
                    return entity

        candidates = [
            self._normalize(raw.o_t),
            self._normalize(raw.a_t),
            self._normalize(raw.y_t),
        ]
        combined = " ".join(t for t in candidates if t)

        for pattern, replacement in _ENTITY_PATTERNS:
            match = re.search(pattern, combined, re.IGNORECASE)
            if match:
                try:
                    entity = match.expand(replacement)
                    if entity and len(entity) > 0:
                        return entity.strip()
                except (IndexError, re.error):
                    continue

        # Fallback: use first significant noun phrase from observation
        obs_text = self._normalize(raw.o_t)
        if obs_text:
            words = obs_text.split()
            # Heuristic: return first capitalized word or descriptive phrase
            for i, w in enumerate(words):
                if w[0].isupper() and len(w) > 2:
                    # Try to grab the next word too for multi-word entities
                    if i + 1 < len(words) and words[i + 1][0].isupper():
                        return f"{w} {words[i + 1]}"
                    return w

        return "unknown"

    def _extract_delta(self, raw: RawEvent) -> List[StateDiff]:
        """Extract observable state change Δs_t from the event.

        When a model is available, delta_s is left to the model (see _run_model).
        In rule-only mode we return an empty list so that the renderer shows '-'
        and does not fabricate changes.
        """
        # Rule-only: no fabricated deltas.  The model prompt now owns delta_s.
        return []

    @classmethod
    def _filter_effective_deltas(cls, raw: RawEvent, delta_s: List[StateDiff]) -> List[StateDiff]:
        """Keep only deltas that are useful progress evidence for the task policy."""
        out: List[StateDiff] = []
        seen: Set[str] = set()
        for sd in delta_s:
            key = str(sd.key).strip()
            old_value = sd.old_value
            new_value = sd.new_value
            if not key:
                continue
            if old_value is not None and new_value is not None and old_value == new_value:
                continue
            dedupe_key = f"{key}\0{old_value}\0{new_value}"
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            out.append(StateDiff(key=key, old_value=old_value, new_value=new_value))
        return out

    @classmethod
    def _has_no_progress_signal(cls, text: Any) -> bool:
        value = cls._normalize(text)
        if not value:
            return False
        return bool(re.search(
            r"\b(no\s+change|unchanged|nothing\s+happened|nothing\s+special|"
            r"you\s+see\s+nothing|see\s+nothing|same\s+as|already|identical)\b",
            value,
            re.IGNORECASE,
        ))

    @classmethod
    def _has_target_related_progress(cls, raw: RawEvent) -> bool:
        result_text = cls._normalize(raw.y_t)
        if not result_text or cls._has_no_progress_signal(result_text):
            return False

        goal_related_terms = cls._goal_related_result_terms(raw)
        if goal_related_terms:
            return any(cls._contains_term(result_text, term) for term in goal_related_terms)

        goal_terms = cls._task_goal_terms(raw)
        if goal_terms:
            return any(cls._contains_term(result_text, term) for term in goal_terms)

        target_terms = cls._target_terms(raw)
        if not target_terms:
            return False
        return any(cls._contains_term(result_text, term) for term in target_terms)

    @classmethod
    def _contains_term(cls, text: Any, term: str) -> bool:
        value = cls._normalize(text)
        needle = cls._normalize(term)
        if not value or not needle:
            return False
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", value, re.IGNORECASE))

    @classmethod
    def _task_goal_terms(cls, raw: RawEvent) -> List[str]:
        goal = cls._normalize(raw.m_t.get("task_goal", ""))
        if not goal:
            return []
        stopwords = {
            "your", "task", "is", "to", "put", "place", "move", "take",
            "pick", "up", "open", "close", "go", "goto", "look", "at",
            "examine", "inspect", "use", "clean", "heat", "cool", "find",
            "with", "and", "then", "in", "into", "on", "onto", "from",
            "of", "the", "a", "an", "one", "two", "three", "four", "five",
            "six", "seven", "eight", "nine", "ten", "some", "all", "for",
            "under", "inside", "near", "by",
        }
        terms: List[str] = []
        for match in re.finditer(r"[a-z]+(?:\s+\d+)?", goal, re.IGNORECASE):
            term = cls._normalize(match.group(0))
            if not term or term in stopwords:
                continue
            if len(term) < 3 and term not in {"cd", "tv"}:
                continue
            terms.append(term)
            if term.endswith("s") and len(term) > 3:
                terms.append(term[:-1])
        return [term for term in dict.fromkeys(terms) if term]

    @classmethod
    def _goal_related_result_terms(cls, raw: RawEvent) -> List[str]:
        goal_terms = cls._task_goal_terms(raw)
        target_terms = cls._target_terms(raw)
        result_terms: List[str] = []
        for term in [*goal_terms, *target_terms]:
            normalized = cls._normalize(term)
            if not normalized:
                continue
            if normalized in goal_terms:
                result_terms.append(normalized)
                continue
            head = normalized.split(" ", 1)[0]
            if head and head in goal_terms:
                result_terms.append(normalized)
                result_terms.append(head)
        return [term for term in dict.fromkeys(result_terms) if term]

    @classmethod
    def _target_terms(cls, raw: RawEvent) -> List[str]:
        terms: List[str] = []
        for key in ("target", "entity_hint", "object_id"):
            value = raw.m_t.get(key)
            if value not in (None, ""):
                terms.append(cls._normalize(value))

        action_text = cls._normalize(raw.a_t)
        patterns = [
            r"\b(?:examine|inspect|take|pick\s+up|go\s+to|goto|open|close|look\s+at|move|use|toggle)\s+(?:the\s+)?([a-z]+(?:\s+\d+)?)",
            r"\b(?:from|in|on|with|to)\s+(?:the\s+)?([a-z]+(?:\s+\d+)?)",
        ]
        for pattern in patterns:
            for match in re.finditer(pattern, action_text, re.IGNORECASE):
                terms.append(cls._normalize(match.group(1)))
        return [term for term in dict.fromkeys(terms) if term]

    def _generate_tags(
        self,
        entity: str,
        act_type: str,
        outcome_type: OutcomeType,
        delta_s: List[StateDiff],
        raw: RawEvent,
    ) -> List[str]:
        """Generate composable index tags for scope filtering."""
        tags: Set[str] = set()

        # Structural tags
        tags.add(f"entity:{entity}")
        tags.add(f"act:{act_type}")
        tags.add(f"outcome:{outcome_type.name.lower()}")

        env_idx = raw.m_t.get("env_idx")
        if env_idx is not None:
            tags.add(f"env:{env_idx}")

        module = raw.m_t.get("module")
        if module:
            tags.add(f"module:{module}")

        obj_id = raw.m_t.get("object_id")
        if obj_id:
            tags.add(f"obj:{obj_id}")

        task_type = raw.m_t.get("task_type")
        if task_type:
            tags.add(f"task:{task_type}")

        action_keyword = raw.m_t.get("action_type")
        if action_keyword:
            tags.add(f"kw:{action_keyword}")

        if raw.m_t.get("is_terminal"):
            tags.add("terminal")
        if raw.m_t.get("is_noop"):
            tags.add("noop")

        if outcome_type == OutcomeType.EXCEPTION:
            tags.add("needs_attention")

        if delta_s:
            tags.add("state_mutation")
            tags.add("has_delta")

        if act_type in ("fix", "modify"):
            tags.add("state_mutation")

        return self._sanitize_tags(tags)

    # ------------------------------------------------------------------
    #  Merge logic (rule + model fallback)
    # ------------------------------------------------------------------

    def _run_model(self, raw: RawEvent) -> Optional[StructuredEvent]:
        """Run the optional model annotator and coerce its output to schema."""
        if self._model_fn is None:
            return None

        payload = self._build_model_prompt(raw) if self._model_input == "prompt" else raw
        self._last_model_prompt = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
        try:
            response = self._model_fn(payload)
        except Exception as exc:
            self._stats["last_model_error"] = f"model call failed: {type(exc).__name__}"
            return None

        self._last_model_response = response
        model_se, error_reason = self._coerce_model_response(response)
        if model_se is not None:
            self._stats["last_model_error"] = ""
            return model_se

        if self._model_input != "prompt":
            self._stats["last_model_error"] = error_reason or "model response could not be parsed"
            return None

        self._stats["model_retries"] += 1
        retry_payload = self._build_retry_prompt(raw, response, error_reason)
        self._last_model_prompt = retry_payload
        try:
            retry_response = self._model_fn(retry_payload)
        except Exception as exc:
            self._stats["last_model_error"] = f"model retry failed: {type(exc).__name__}"
            return None

        self._last_model_response = retry_response
        retry_se, retry_error = self._coerce_model_response(retry_response)
        self._stats["last_model_error"] = retry_error or error_reason or "model retry produced no usable structured event"
        return retry_se

    @staticmethod
    def _truncate(value: Any, max_chars: int) -> str:
        if isinstance(value, str):
            return value[:max_chars] + "..." if len(value) > max_chars else value
        if value is None:
            return ""
        text = str(value)
        return text[:max_chars] + "..." if len(text) > max_chars else text

    def _build_model_prompt(self, raw: RawEvent) -> str:
        """Build a compact JSON-only prompt for an instruction model."""
        if self._prompt_profile == "mind2web":
            return self._build_mind2web_model_prompt(raw)

        event_json = json.dumps({
            "observation": self._truncate(raw.o_t, 4096),
            "action": self._truncate(raw.a_t, 256),
            "result": self._truncate(raw.y_t, 1024),
            "reward": raw.r_t,
            "metadata": self._truncate(raw.m_t, 512),
        }, ensure_ascii=False, default=str)

        existing_keys = ", ".join(sorted(self._delta_key_history)) if self._delta_key_history else "(none yet)"

        return (
            "You are phi, a structured event annotator for MemCompiler.\n"
            "Extract ALL state changes from the current event. Return JSON only.\n"
            "Return Schema:\n"
            "{\n"
            '  "entity": "primary object or unknown",\n'
            '  "act_type": "put|go|open|look|examine|other",\n'
            '  "delta_s": [{"key": "...", "new_value": "..."}, ...],\n'
            "}\n"
            f"Existing tracked keys: {existing_keys}\n"
            "Rules:\n"
            "1. Reuse an existing key when the semantic meaning matches. Create a new key only for genuinely new concepts. New keys should be short (e.g. \"location\", \"held_object\").\n"
            "2. Always provide key and new_value in delta_s. Always omit old_value.\n"
            "3. Noop/wait/terminal actions: act_type=noop or terminate, entity=unknown, delta_s=[].\n"
            "4. Extract every state change that happened in this event. One action may affects multiple things. Each key can appear at most once in delta_s — never output the same key with different values.\n"
            "5. Fill in the act_type with the verb in action.\n"
            "Examples:\n"
            "- action='go to drawer 1', result='You arrive at drawer 1. The drawer 1 is closed.' ->return {\"entity\":\"drawer 1\",\"act_type\":\"go\",\"delta_s\":[{\"key\":\"location\",\"new_value\":\"drawer 1\"},{\"key\":\"drawer 1\",\"new_value\":\"closed\"}]}\n"
            "- action='open cabinet 1', result='You open the cabinet 1. The cabinet 1 is open.' ->return{\"entity\":\"cabinet 1\",\"act_type\":\"open\",\"delta_s\":[{\"key\":\"cabinet 1\",\"new_value\":\"open\"}]}\n"
            "- action='put mug in cabinet 1', result='You put the mug in cabinet 1.' ->return{\"entity\":\"mug\",\"act_type\":\"put\",\"delta_s\":[{\"key\":\"held_object\",\"new_value\":\"(none)\"},{\"key\":\"mug\",\"new_value\":\"inside cabinet 1\"}]}\n"
            "- action='look at drawer 1', result='drawer 1 is closed' -> return{\"entity\":\"drawer 1\",\"act_type\":\"look\",\"delta_s\":[{\"key\":\"drawer 1\",\"new_value\":\"closed\"}]}\n"
            "- action='take toiletpaper from drawer 2', result='You take the toiletpaper from the drawer 2.' ->return {\"entity\":\"toiletpaper\",\"act_type\":\"pick\",\"delta_s\":[{\"key\":\"held_object\",\"new_value\":\"toiletpaper\"},{\"key\":\"toiletpaper\",\"new_value\":\"removed from drawer 2\"}]}\n"
            "- action='move toiletpaper 3 to drawer 2', result='You move the toiletpaper 3 to the drawer 2.' ->return {\"entity\":\"toiletpaper 3\",\"act_type\":\"put\",\"delta_s\":[{\"key\":\"held_object\",\"new_value\":\"(none)\"},{\"key\":\"toiletpaper 3\",\"new_value\":\"inside drawer 2\"}]}\n"
            f"EVENT:\n{event_json}"
        )

    def _build_mind2web_model_prompt(self, raw: RawEvent) -> str:
        """Build a Mind2Web-specific structured-event prompt."""
        event_payload = raw.m_t.get("mind2web_phi_event") if isinstance(raw.m_t, Mapping) else None
        if not is_mind2web_phi_event(event_payload):
            event_payload = build_mind2web_phi_event(
                before_observation=raw.o_t,
                action=raw.a_t,
                after_observation=raw.y_t,
            )
        event_json = json.dumps(event_payload, ensure_ascii=False, default=str)

        allowed_keys = ", ".join(MIND2WEB_DELTA_KEYS)

        return (
            "You are phi, a structured event annotator for Mind2Web web-agent trajectories.\n"
            "Extract the semantic state slot changed by the current web action from the compact transition summary. Return JSON only.\n"
            "Return Schema:\n"
            "{\n"
            '  "entity": "stable semantic slot, not a DOM ref or backend_node_id",\n'
            '  "act_type": "click|type|select|navigate|submit|other",\n'
            '  "outcome_type": "state_update|no_observed_change|exception",\n'
            '  "delta_s": [{"key": "one fixed key", "new_value": "new state value"}, ...],\n'
            '  "tags": []\n'
            "}\n"
            f"Allowed delta_s.key values: {allowed_keys}.\n"
            "Key meanings:\n"
            "- page_state: page, section, route, or main content area changed.\n"
            "- overlay_state: menu, dialog, dropdown, modal, or side panel opened/closed.\n"
            "- field_value: text input or typed form field value changed.\n"
            "- choice_value: select, checkbox, radio, option, or suggestion choice changed.\n"
            "- result_state: search results, candidate list, inventory, or visible result set changed.\n"
            "- workflow_state: task/process stage changed, such as order, submit, continue, checkout, or form progress.\n"
            "Rules:\n"
            "1. Use only the allowed delta_s.key values. Never invent a new key.\n"
            "2. entity must name the concrete state slot, such as zip, range, site_menu, location_suggestion, gift_card_recipient_email, search_results, or checkout_flow.\n"
            "3. entity should not be a raw ref, backend_node_id, bounding box, or generic UI role like button/link/textbox unless that is truly the stable slot.\n"
            "4. The EVENT contains before_summary, action, after_summary, and summary_diff. Use summary_diff first, then before/after summaries for context.\n"
            "5. Do not output unchanged keys. Do not output empty new_value for unchanged state.\n"
            "6. For TYPE actions, usually use key=field_value with entity equal to the field slot and new_value equal to the typed value.\n"
            "7. For SELECT, checkbox, radio, or clicked suggestion actions, usually use key=choice_value.\n"
            "8. For menu/dialog/dropdown open or close, use key=overlay_state.\n"
            "9. For navigation/content transitions, use key=page_state; add result_state only when a result/list/candidate set changed.\n"
            "10. If there is no observable state change, use outcome_type=no_observed_change and delta_s=[].\n"
            "Examples:\n"
            "Example 1 EVENT:\n"
            "{\"before_summary\":{\"surface_state\":\"form\",\"focus_label\":\"zip\",\"focus_kind\":\"textbox\",\"state_flags\":{\"has_form\":true,\"has_search\":true}},"
            "\"action\":{\"op\":\"TYPE\",\"target\":\"input zip enter zip\",\"value\":\"60602\"},"
            "\"after_summary\":{\"surface_state\":\"form\",\"focus_label\":\"zip\",\"focus_kind\":\"textbox\",\"typed_value\":\"60602\",\"state_flags\":{\"has_form\":true,\"has_search\":true}},"
            "\"summary_diff\":{\"changed_keys\":[\"typed_value\"],\"updates\":{\"typed_value\":{\"old\":null,\"new\":\"60602\"}}}}\n"
            "Example 1 RETURN:\n"
            "{\"entity\":\"zip\",\"act_type\":\"type\",\"outcome_type\":\"state_update\",\"delta_s\":[{\"key\":\"field_value\",\"new_value\":\"60602\"}],\"tags\":[]}\n"
            "Example 2 EVENT:\n"
            "{\"before_summary\":{\"surface_state\":\"form\",\"focus_label\":\"range\",\"focus_kind\":\"combobox\",\"state_flags\":{\"has_form\":true}},"
            "\"action\":{\"op\":\"SELECT\",\"target\":\"select range\",\"value\":\"50 miles\"},"
            "\"after_summary\":{\"surface_state\":\"form\",\"focus_label\":\"range\",\"focus_kind\":\"combobox\",\"typed_value\":\"50 miles\",\"state_flags\":{\"has_form\":true}},"
            "\"summary_diff\":{\"changed_keys\":[\"typed_value\"],\"updates\":{\"typed_value\":{\"old\":null,\"new\":\"50 miles\"}}}}\n"
            "Example 2 RETURN:\n"
            "{\"entity\":\"range\",\"act_type\":\"select\",\"outcome_type\":\"state_update\",\"delta_s\":[{\"key\":\"choice_value\",\"new_value\":\"50 miles\"}],\"tags\":[]}\n"
            "Example 3 EVENT:\n"
            "{\"before_summary\":{\"surface_state\":\"navigation_header\",\"focus_label\":\"Menu\",\"focus_kind\":\"button\",\"state_flags\":{\"menu_open\":false}},"
            "\"action\":{\"op\":\"CLICK\",\"target\":\"button Menu\",\"value\":null},"
            "\"after_summary\":{\"surface_state\":\"navigation_menu\",\"focus_label\":\"Menu\",\"focus_kind\":\"button\",\"state_flags\":{\"menu_open\":true}},"
            "\"summary_diff\":{\"changed_keys\":[\"surface_state\",\"state_flags\"],\"updates\":{\"surface_state\":{\"old\":\"navigation_header\",\"new\":\"navigation_menu\"},\"state_flags.menu_open\":{\"old\":false,\"new\":true}}}}\n"
            "Example 3 RETURN:\n"
            "{\"entity\":\"site_menu\",\"act_type\":\"click\",\"outcome_type\":\"state_update\",\"delta_s\":[{\"key\":\"overlay_state\",\"new_value\":\"open\"}],\"tags\":[]}\n"
            "Example 4 EVENT:\n"
            "{\"before_summary\":{\"surface_state\":\"navigation\",\"focus_label\":\"View Inventory\",\"focus_kind\":\"link\",\"state_flags\":{\"has_form\":false,\"has_search\":false}},"
            "\"action\":{\"op\":\"CLICK\",\"target\":\"a View Inventory\",\"value\":null},"
            "\"after_summary\":{\"surface_state\":\"form\",\"state_flags\":{\"has_form\":true,\"has_search\":true},\"visible_ctas\":[\"zip\",\"range\"]},"
            "\"summary_diff\":{\"changed_keys\":[\"surface_state\",\"visible_ctas\",\"state_flags\"],\"updates\":{\"surface_state\":{\"old\":\"navigation\",\"new\":\"form\"},\"state_flags.has_form\":{\"old\":false,\"new\":true},\"state_flags.has_search\":{\"old\":false,\"new\":true}}}}\n"
            "Example 4 RETURN:\n"
            "{\"entity\":\"inventory_results\",\"act_type\":\"click\",\"outcome_type\":\"state_update\",\"delta_s\":[{\"key\":\"page_state\",\"new_value\":\"inventory search form\"},{\"key\":\"result_state\",\"new_value\":\"inventory filters visible\"}],\"tags\":[]}\n"
            f"EVENT:\n{event_json}"
        )

    def _coerce_model_response(self, response: Any) -> tuple[Optional[StructuredEvent], str]:
        """Accept StructuredEvent, dict, or JSON text from the model."""
        if response is None:
            return None, "empty model response"
        if isinstance(response, StructuredEvent):
            return response, ""
        if isinstance(response, Mapping):
            structured = self._structured_from_mapping(response)
            return structured, "" if structured is not None else "mapping response missing required structured fields"
        if isinstance(response, str):
            text = response.strip()
            start = text.find("{")
            end = text.rfind("}") + 1
            if start < 0 or end <= start:
                return None, "response does not contain a JSON object"
            try:
                data = json.loads(text[start:end])
            except json.JSONDecodeError as exc:
                return None, f"invalid JSON: {exc.msg}"
            if isinstance(data, Mapping):
                structured = self._structured_from_mapping(data)
                return structured, "" if structured is not None else "JSON object missing required structured fields"
            return None, "JSON payload is not an object"
        return None, f"unsupported response type: {type(response).__name__}"

    def _structured_from_mapping(self, data: Mapping[str, Any]) -> Optional[StructuredEvent]:
        """Parse a model JSON mapping into a StructuredEvent."""
        if "structured_event" in data and isinstance(data["structured_event"], Mapping):
            data = data["structured_event"]

        has_entity = any(k in data for k in ("entity",))
        has_action = any(k in data for k in ("act_type", "action_type"))
        has_outcome = any(k in data for k in ("outcome_type", "outcome"))
        if not (has_entity or has_action or has_outcome):
            return None

        entity = str(data.get("entity") or "unknown").strip() or "unknown"
        act_type = self._parse_action_type(data.get("act_type", data.get("action_type")))
        outcome = self._parse_outcome_type(data.get("outcome_type", data.get("outcome")))
        delta_s = self._parse_delta_list(data.get("delta_s", data.get("deltas", [])))
        tags_raw = data.get("tags", [])
        tags = [str(t).strip() for t in tags_raw if str(t).strip()] if isinstance(tags_raw, list) else []

        try:
            timestamp = float(data.get("time", data.get("timestamp", -1.0)))
        except (TypeError, ValueError):
            timestamp = -1.0

        return StructuredEvent(
            time=timestamp,
            entity=entity,
            act_type=act_type,
            outcome_type=outcome,
            delta_s=delta_s,
            tags=tags,
        )

    def _build_retry_prompt(self, raw: RawEvent, previous_response: Any, error_reason: str) -> str:
        if self._prompt_profile == "mind2web":
            previous_text = self._truncate(previous_response, 1000)
            return (
                "Your previous response was not valid enough to parse into Mind2Web structured event JSON.\n"
                f"Parsing issue: {error_reason or 'unknown parse error'}.\n"
                "Return exactly one valid JSON object and nothing else. Do not use markdown fences.\n"
                "Remember: delta_s.key must be one of "
                f"{', '.join(MIND2WEB_DELTA_KEYS)}; delta_s must be sparse and must not include empty unchanged values.\n"
                f"{self._build_mind2web_model_prompt(raw)}\n"
                f"PREVIOUS_RESPONSE:\n{previous_text}"
            )

        event_json = json.dumps({
            "observation": self._truncate(raw.o_t, 4096),
            "action": self._truncate(raw.a_t, 256),
            "result": self._truncate(raw.y_t, 1024),
            "reward": raw.r_t,
            "metadata": self._truncate(raw.m_t, 512),
        }, ensure_ascii=False, default=str)
        previous_text = self._truncate(previous_response, 1000)
        return (
            "Your previous response was not valid enough to parse into the required structured event JSON.\n"
            f"Parsing issue: {error_reason or 'unknown parse error'}.\n"
            "Return exactly one valid JSON object and nothing else.\n"
            "Do not use markdown fences. Do not add explanation.\n"
            "Required keys: entity, act_type, outcome_type, delta_s, tags.\n"
            "Allowed act_type values: put, go, open, look, examine, other.\n"
            "Allowed outcome_type values: exception, state_update, no_observed_change.\n"
            "delta_s must be a JSON list. tags must be a JSON list.\n"
            f"EVENT:\n{event_json}\n"
            f"PREVIOUS_RESPONSE:\n{previous_text}"
        )

    @staticmethod
    def _parse_action_type(raw_value: Any) -> str:
        if raw_value is None:
            return "other"
        if isinstance(raw_value, str):
            return raw_value.strip().lower() or "other"
        if isinstance(raw_value, list):
            return str(raw_value[0]).strip().lower() if raw_value else "other"
        return str(raw_value).strip().lower() or "other"

    @staticmethod
    def _normalize_mind2web_delta_key(key: Any) -> str:
        return str(key or "").strip().lower().replace("-", "_").replace(" ", "_")

    @classmethod
    def _filter_mind2web_deltas(cls, delta_s: List[StateDiff]) -> List[StateDiff]:
        """Keep Mind2Web deltas inside the fixed semantic key schema."""
        allowed = set(MIND2WEB_DELTA_KEYS)
        out: List[StateDiff] = []
        for sd in delta_s:
            key = cls._normalize_mind2web_delta_key(sd.key)
            if key not in allowed:
                continue
            new_value = sd.new_value
            if new_value is None:
                continue
            if isinstance(new_value, str) and not new_value.strip():
                continue
            out.append(StateDiff(key=key, old_value=sd.old_value, new_value=new_value))
        return out

    @staticmethod
    def _parse_outcome_type(raw_value: Any) -> OutcomeType:
        if raw_value is None:
            return OutcomeType.NO_OBSERVED_CHANGE
        if isinstance(raw_value, OutcomeType):
            return raw_value
        values = raw_value if isinstance(raw_value, list) else re.split(r"[|,/\s]+", str(raw_value))
        mapping = {m.name.lower(): m for m in OutcomeType}
        aliases = {
            "ok": OutcomeType.NO_OBSERVED_CHANGE,
            "done": OutcomeType.NO_OBSERVED_CHANGE,
            "success": OutcomeType.NO_OBSERVED_CHANGE,
            "successful": OutcomeType.NO_OBSERVED_CHANGE,
            "failed": OutcomeType.NO_OBSERVED_CHANGE,
            "fail": OutcomeType.NO_OBSERVED_CHANGE,
            "failure": OutcomeType.NO_OBSERVED_CHANGE,
            "nochange": OutcomeType.NO_OBSERVED_CHANGE,
            "no_change": OutcomeType.NO_OBSERVED_CHANGE,
            "unchanged": OutcomeType.NO_OBSERVED_CHANGE,
            "no_observed_change": OutcomeType.NO_OBSERVED_CHANGE,
            "statechange": OutcomeType.STATE_UPDATE,
            "state_change": OutcomeType.STATE_UPDATE,
            "stateupdate": OutcomeType.STATE_UPDATE,
            "state_update": OutcomeType.STATE_UPDATE,
            "changed": OutcomeType.STATE_UPDATE,
            "error": OutcomeType.EXCEPTION,
            "exception": OutcomeType.EXCEPTION,
        }
        for value in values:
            key = str(value).strip().lower().replace("-", "_")
            if not key:
                continue
            parsed = mapping.get(key) or aliases.get(key)
            if parsed is not None:
                return parsed
        return OutcomeType.NO_OBSERVED_CHANGE

    @staticmethod
    def _parse_delta_list(raw_value: Any) -> List[StateDiff]:
        if not isinstance(raw_value, list):
            return []
        deltas: List[StateDiff] = []
        for item in raw_value:
            if isinstance(item, StateDiff):
                deltas.append(item)
                continue
            if isinstance(item, Mapping):
                key = str(item.get("key", "")).strip()
                if not key:
                    continue
                deltas.append(StateDiff(
                    key=key,
                    old_value=item.get("old_value", item.get("old")),
                    new_value=item.get("new_value", item.get("new", "unknown")),
                ))
        return deltas

    def _validate_model_output(
        self,
        raw: RawEvent,
        rule_se: StructuredEvent,
        model_se: StructuredEvent,
    ) -> StructuredEvent:
        """Validate model fields and preserve hard rule-derived evidence."""
        timestamp = raw.m_t.get("timestamp", model_se.time)
        try:
            timestamp = float(timestamp)
        except (TypeError, ValueError):
            timestamp = rule_se.time

        has_explicit_entity = any(
            raw.m_t.get(key) not in (None, "")
            for key in ("entity_hint", "target", "object_id", "backend_node_id", "node_id")
        )
        has_explicit_action = raw.m_t.get("action_type") not in (None, "")

        if has_explicit_entity and rule_se.entity != "unknown" and self._prompt_profile != "mind2web":
            entity = rule_se.entity
        else:
            entity = model_se.entity if model_se.entity and model_se.entity != "unknown" else rule_se.entity

        if has_explicit_action and rule_se.act_type != "other":
            act_type = rule_se.act_type
        else:
            act_type = model_se.act_type if model_se.act_type != "other" else rule_se.act_type

        outcome = model_se.outcome_type or rule_se.outcome_type

        hard_outcome = self._classify_outcome(raw)
        if hard_outcome == OutcomeType.EXCEPTION:
            outcome = hard_outcome

        model_delta_candidates = model_se.delta_s
        if self._prompt_profile == "mind2web":
            model_delta_candidates = self._filter_mind2web_deltas(model_delta_candidates)
        model_deltas = self._filter_effective_deltas(raw, model_delta_candidates)
        rule_deltas = self._filter_effective_deltas(raw, rule_se.delta_s)
        has_hard_delta = bool(rule_deltas) and (
            raw.m_t.get("interaction_delta")
            or str(raw.m_t.get("dataset", "")).lower() == "mind2web"
            or raw.m_t.get("value") not in (None, "")
        )
        if has_hard_delta:
            # Mind2Web already gives the executed action target/value in
            # metadata.  Treat that as hard evidence and let phi only add
            # extra deltas instead of replacing the exact web interaction.
            delta_s = list(rule_deltas)
            rule_keys = {sd.key for sd in rule_deltas}
            delta_s.extend(sd for sd in model_deltas if sd.key not in rule_keys)
        else:
            delta_s = model_deltas or rule_deltas

        structural_prefixes = ("entity:", "act:", "outcome:")
        tags = self._sanitize_tags(
            {
                t for t in (set(model_se.tags) | set(rule_se.tags))
                if not str(t).startswith(structural_prefixes)
            }
        )
        return StructuredEvent(
            time=timestamp,
            entity=entity,
            act_type=act_type,
            outcome_type=outcome,
            delta_s=delta_s,
            tags=tags,
        )

    @staticmethod
    def _dedupe_deltas(delta_s: List[StateDiff]) -> List[StateDiff]:
        """Remove duplicate or no-op deltas from model output."""
        out: List[StateDiff] = []
        seen: Set[str] = set()
        for sd in delta_s:
            key = str(sd.key).strip()
            if not key:
                continue
            if sd.old_value is not None and sd.new_value is not None and sd.old_value == sd.new_value:
                continue
            dedupe_key = f"{key}\0{sd.old_value}\0{sd.new_value}"
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            out.append(StateDiff(key=key, old_value=sd.old_value, new_value=sd.new_value))
        return out

    @staticmethod
    def _sanitize_tags(tags: Set[str]) -> List[str]:
        allowed_prefixes = ("entity:", "act:", "outcome:", "task:", "kw:", "env:", "module:", "obj:")
        allowed_singletons = {
            "needs_attention", "completed", "state_mutation", "has_delta",
            "terminal", "noop", "unproductive_repeat",
        }
        cleaned: Set[str] = set()
        for tag in tags:
            tag = str(tag).strip()
            if not tag:
                continue
            if tag.startswith(allowed_prefixes) or tag in allowed_singletons:
                cleaned.add(tag)
        return sorted(cleaned)

    def _merge(
        self, rule_se: StructuredEvent, model_se: StructuredEvent
    ) -> StructuredEvent:
        """Merge model output into rule output, preferring model for fields
        where rule gave a default / low-confidence value."""
        entity = rule_se.entity if rule_se.entity != "unknown" else model_se.entity
        act_type = rule_se.act_type if rule_se.act_type != "other" else model_se.act_type
        outcome = (
            model_se.outcome_type
            if rule_se.outcome_type == OutcomeType.NO_OBSERVED_CHANGE and model_se.outcome_type != OutcomeType.NO_OBSERVED_CHANGE
            else rule_se.outcome_type
        )
        rule_keys = {sd.key for sd in rule_se.delta_s}
        delta = list(rule_se.delta_s) + [
            sd for sd in model_se.delta_s if sd.key not in rule_keys
        ]
        if outcome != OutcomeType.EXCEPTION:
            outcome = OutcomeType.STATE_UPDATE if delta else OutcomeType.NO_OBSERVED_CHANGE
        tags = self._sanitize_tags(set(rule_se.tags) | set(model_se.tags))

        return StructuredEvent(
            time=rule_se.time,
            entity=entity,
            act_type=act_type,
            outcome_type=outcome,
            delta_s=delta,
            tags=tags,
        )

    # ------------------------------------------------------------------
    #  Util
    # ------------------------------------------------------------------

    @staticmethod
    def _attach_raw_metadata(se: StructuredEvent, raw: RawEvent) -> StructuredEvent:
        """Carry raw action text for view renderers without changing the IR schema."""
        action_label = raw.m_t.get("action_label", raw.a_t)
        try:
            action_label = str(action_label)
        except Exception:
            action_label = ""
        se.action_label = action_label
        se.raw_action = raw.a_t
        se.step_idx = raw.m_t.get("step_idx", raw.m_t.get("timestamp"))
        se.dataset = raw.m_t.get("dataset")
        se.interaction_delta = bool(raw.m_t.get("interaction_delta"))
        return se

    def _log_invalid_sample(self, raw: RawEvent, error_reason: str) -> None:
        if not self._invalid_log_path or self._invalid_log_count >= self._invalid_log_limit:
            return
        try:
            os.makedirs(os.path.dirname(self._invalid_log_path) or ".", exist_ok=True)
            record = {
                "error_reason": error_reason,
                "prompt": self._last_model_prompt,
                "response": self._last_model_response if isinstance(self._last_model_response, str) else json.dumps(self._last_model_response, ensure_ascii=False, default=str),
                "action": raw.a_t,
                "result": raw.y_t,
                "metadata": raw.m_t,
            }
            with open(self._invalid_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._invalid_log_count += 1
        except Exception:
            pass

    @staticmethod
    def _normalize(val: Any) -> str:
        """Convert diverse action/observation types to a string for matching."""
        if val is None:
            return ""
        if isinstance(val, str):
            return val.lower().strip()
        if isinstance(val, (list, tuple)):
            return " ".join(EventAnnotator._normalize(v) for v in val)
        if isinstance(val, dict):
            # Concatenate all string values
            parts = []
            for v in val.values():
                parts.append(EventAnnotator._normalize(v))
            return " ".join(parts)
        return str(val).lower().strip()

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)


# ===========================================================================
# Batch annotation helper
# ===========================================================================

def annotate_batch(
    raw_batch: List[RawEvent],
    annotator: EventAnnotator,
) -> List[StructuredEvent]:
    """Annotate a batch of raw events (one per environment)."""
    return [annotator(raw) for raw in raw_batch]
