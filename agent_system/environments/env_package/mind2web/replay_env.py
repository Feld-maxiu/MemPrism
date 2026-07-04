from __future__ import annotations

import json
import re
from dataclasses import asdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from agent_system.environments.env_package.mind2web.data import load_task_from_metadata
from agent_system.environments.env_package.mind2web.snapshot import CompactSnapshot, build_openclaw_style_snapshot
from agent_system.environments.prompts.mind2web import (
    DEFAULT_ACTION_SCHEMA,
    build_mind2web_messages,
    flatten_mind2web_messages,
)


VALID_OPS = {"CLICK", "TYPE", "SELECT"}
ROLE_EQUIVALENTS = {
    "searchbox": {"textbox", "searchbox"},
    "textbox": {"textbox", "searchbox"},
    "combobox": {"combobox", "listbox", "option"},
    "link": {"link"},
    "button": {"button"},
    "checkbox": {"checkbox"},
    "radio": {"radio"},
    "option": {"option", "combobox"},
}


def _normalize_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text or None


def _extract_action_payload(text: str) -> str:
    action_match = re.search(r"<action>\s*(\{.*?\})\s*</action>", text, flags=re.IGNORECASE | re.DOTALL)
    if action_match:
        return action_match.group(1)
    json_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return json_match.group(0) if json_match else ""


def _extract_action_op_hint(text: str) -> str:
    match = re.search(r"\bAction\s*:\s*(CLICK|TYPE|SELECT)\b", text, flags=re.IGNORECASE)
    return str(match.group(1)).strip().upper() if match else ""


def parse_model_action(text: str) -> Optional[Dict[str, Any]]:
    text = str(text or "")
    payload = _extract_action_payload(text)
    if not payload:
        return None
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, Mapping):
        return None

    op = str(parsed.get("op") or _extract_action_op_hint(text) or "").strip().upper()
    ref = str(parsed.get("ref") or "").strip().lower()
    if op not in VALID_OPS:
        return None
    if not re.fullmatch(r"e\d+", ref):
        return None
    return {
        "op": op,
        "ref": ref,
        "value": _normalize_text(parsed.get("value")),
    }


def _gold_action(step: Mapping[str, Any]) -> Dict[str, Any]:
    operation = step.get("operation") or {}
    action_repr = str(step.get("action_repr") or "").strip()
    return {
        "op": str(operation.get("op") or "CLICK").strip().upper(),
        "value": _normalize_text(operation.get("value")),
        "positive_backend_node_ids": sorted(
            {
                str(candidate.get("backend_node_id") or "").strip()
                for candidate in (step.get("pos_candidates") or [])
                if str(candidate.get("backend_node_id") or "").strip()
            }
        ),
        "action_repr": action_repr,
    }


def _parse_action_repr(action_repr: str) -> Dict[str, str]:
    raw = " ".join(str(action_repr or "").split())
    if not raw:
        return {"role": "", "target_text": "", "op": "", "value": ""}
    match = re.match(
        r"^\[(?P<role>[^\]]*)\]\s*(?P<target>.*?)\s*->\s*(?P<op>CLICK|TYPE|SELECT|HOVER|ENTER)(?:\s*:\s*(?P<value>.*))?$",
        raw,
        flags=re.IGNORECASE,
    )
    if not match:
        return {"role": "", "target_text": raw, "op": "", "value": ""}
    return {
        "role": str(match.group("role") or "").strip().lower(),
        "target_text": str(match.group("target") or "").strip(" ."),
        "op": str(match.group("op") or "").strip().upper(),
        "value": _normalize_text(match.group("value")) or "",
    }


def _role_matches(expected_role: str, actual_role: str) -> bool:
    expected_role = str(expected_role or "").strip().lower()
    actual_role = str(actual_role or "").strip().lower()
    if not expected_role:
        return True
    if expected_role == actual_role:
        return True
    return actual_role in ROLE_EQUIVALENTS.get(expected_role, {expected_role})


def _text_matches(expected_text: str, actual_text: str) -> bool:
    expected_text = str(_normalize_text(expected_text) or "").lower()
    actual_text = str(_normalize_text(actual_text) or "").lower()
    if not expected_text:
        return True
    if expected_text in actual_text or actual_text in expected_text:
        return True
    return SequenceMatcher(None, expected_text, actual_text).ratio() >= 0.72


def _expected_refs_for_step(gold_action: Mapping[str, Any], snapshot: CompactSnapshot) -> tuple[set[str], str]:
    positive_backend_node_ids = set(gold_action.get("positive_backend_node_ids") or [])
    if positive_backend_node_ids:
        return (
            {
                element.ref
                for element in snapshot.elements
                if str(element.backend_node_id or "").strip() in positive_backend_node_ids
            },
            "pos_candidates",
        )
    expected_repr = _parse_action_repr(str(gold_action.get("action_repr") or ""))
    return (
        {
            element.ref
            for element in snapshot.elements
            if _role_matches(expected_repr.get("role", ""), element.role)
            and _text_matches(expected_repr.get("target_text", ""), element.search_text)
        },
        "action_repr_fuzzy",
    )


class Mind2WebReplayEnv:
    def __init__(self, mind2web_data_root: Path | str, index_records: Iterable[Mapping[str, Any]], history_length: int = 4):
        self.data_root = Path(mind2web_data_root).expanduser().resolve()
        self.index_records = list(index_records)
        self.history_length = max(0, int(history_length))
        self.current_index = -1
        self.current_task: Optional[Mapping[str, Any]] = None
        self.current_steps: List[Mapping[str, Any]] = []
        self.current_step_idx = 0
        self.correct_steps = 0
        self._current_snapshot: Optional[CompactSnapshot] = None
        self._done = False

    def reset(self, index: int = 0):
        self.current_index = int(index)
        self.current_task = load_task_from_metadata(self.data_root, self.index_records[self.current_index]["metadata"])
        self.current_steps = list(self.current_task.get("actions") or [])
        self.current_step_idx = 0
        self.correct_steps = 0
        self._done = False
        observation, info = self._build_current_observation()
        return observation, info

    def close(self) -> None:
        self._done = True

    def current_info(self) -> Dict[str, Any]:
        if self.current_task is None or self._current_snapshot is None:
            raise RuntimeError("Environment must be reset before requesting step info")
        step = self.current_steps[self.current_step_idx]
        step_with_repr = dict(step)
        if "action_repr" not in step_with_repr:
            action_reprs = self.current_task.get("action_reprs") or []
            step_with_repr["action_repr"] = action_reprs[self.current_step_idx] if self.current_step_idx < len(action_reprs) else ""
        return {
            "trajectory_id": str(
                self.current_task.get("annotation_id")
                or self.index_records[self.current_index].get("id")
                or f"episode-{self.current_index}"
            ),
            "split": str(self.index_records[self.current_index]["metadata"].get("split") or ""),
            "step_idx": self.current_step_idx,
            "gold_action": _gold_action(step_with_repr),
            "snapshot": self._current_snapshot,
            "snapshot_dict": {
                "snapshot_text": self._current_snapshot.snapshot_text,
                "html_field_used": self._current_snapshot.html_field_used,
                "used_raw_fallback": self._current_snapshot.used_raw_fallback,
                "elements": [asdict(element) for element in self._current_snapshot.elements],
            },
            "prompt": self.build_prompt(),
        }

    def build_messages(self) -> List[Dict[str, str]]:
        if self.current_task is None or self._current_snapshot is None:
            raise RuntimeError("Environment must be reset before building messages")
        return build_mind2web_messages(
            task_description=str(self.current_task.get("confirmed_task") or ""),
            current_observation=self._current_snapshot.snapshot_text,
            previous_actions=self._previous_action_reprs(),
            action_schema=DEFAULT_ACTION_SCHEMA,
            html_field=self._current_snapshot.html_field_used,
            step_idx=self.current_step_idx,
        )

    def build_prompt(self) -> str:
        return flatten_mind2web_messages(self.build_messages())

    def step(self, action: Optional[Mapping[str, Any] | str]):
        if self._done:
            raise RuntimeError("Episode is already done")
        if self.current_task is None:
            raise RuntimeError("Environment must be reset before stepping")

        parsed_action = parse_model_action(action) if isinstance(action, str) else _normalize_action_dict(action)
        step = dict(self.current_steps[self.current_step_idx])
        action_reprs = self.current_task.get("action_reprs") or []
        step["action_repr"] = action_reprs[self.current_step_idx] if self.current_step_idx < len(action_reprs) else ""
        gold_action = _gold_action(step)
        snapshot = self._current_snapshot
        expected_refs, match_mode = _expected_refs_for_step(gold_action, snapshot) if snapshot is not None else (set(), "none")

        parse_failed = parsed_action is None
        invalid_ref = bool(parsed_action and snapshot and parsed_action["ref"] not in {element.ref for element in snapshot.elements})
        op_match = bool(parsed_action and parsed_action["op"] == gold_action["op"])
        ref_match = bool(parsed_action and parsed_action["ref"] in expected_refs)
        value_match = True
        if gold_action["op"] in {"TYPE", "SELECT"}:
            gold_value = _normalize_text(gold_action.get("value"))
            pred_value = _normalize_text(parsed_action.get("value")) if parsed_action else None
            value_match = pred_value == gold_value

        is_correct = bool(parsed_action and op_match and ref_match and value_match)
        evaluated_step_idx = self.current_step_idx
        if is_correct:
            self.correct_steps += 1

        self.current_step_idx += 1
        done = self.current_step_idx >= len(self.current_steps)
        self._done = done
        won = done and self.correct_steps == len(self.current_steps)

        if done:
            return "", (1.0 if is_correct else 0.0), True, self._build_step_info(
                parsed_action,
                gold_action,
                evaluated_step_idx,
                parse_failed=parse_failed,
                invalid_ref=invalid_ref,
                is_correct=is_correct,
                won=won,
                match_mode=match_mode,
            )

        next_observation, _ = self._build_current_observation()
        return next_observation, (1.0 if is_correct else 0.0), False, self._build_step_info(
            parsed_action,
            gold_action,
            evaluated_step_idx,
            parse_failed=parse_failed,
            invalid_ref=invalid_ref,
            is_correct=is_correct,
            won=False,
            match_mode=match_mode,
        )

    def _build_current_observation(self):
        step = self.current_steps[self.current_step_idx]
        snapshot = build_openclaw_style_snapshot(step)
        self._current_snapshot = snapshot
        return snapshot.snapshot_text, self.current_info()

    def _previous_action_reprs(self) -> List[str]:
        if self.current_task is None or self.current_step_idx <= 0:
            return []
        action_reprs = self.current_task.get("action_reprs") or []
        if not isinstance(action_reprs, list):
            return []
        return [str(item).strip() for item in action_reprs[: self.current_step_idx] if str(item).strip()]

    def _build_step_info(
        self,
        parsed_action: Optional[Mapping[str, Any]],
        gold_action: Mapping[str, Any],
        evaluated_step_idx: int,
        parse_failed: bool,
        invalid_ref: bool,
        is_correct: bool,
        won: bool,
        match_mode: str = "none",
    ) -> Dict[str, Any]:
        total_steps = len(self.current_steps)
        return {
            "trajectory_id": str(self.current_task.get("annotation_id") or ""),
            "split": str(self.index_records[self.current_index]["metadata"].get("split") or ""),
            "step_idx": evaluated_step_idx,
            "predicted_action": dict(parsed_action) if parsed_action is not None else None,
            "gold_action": dict(gold_action),
            "parse_failed": parse_failed,
            "invalid_ref": invalid_ref,
            "is_correct": is_correct,
            "won": won,
            "match_mode": match_mode,
            "num_correct_steps": self.correct_steps,
            "total_steps": total_steps,
            "action_accuracy": self.correct_steps / total_steps if total_steps else 0.0,
        }


def _normalize_action_dict(action: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if action is None:
        return None
    if not isinstance(action, Mapping):
        return None
    op = str(action.get("op") or "").strip().upper()
    ref = str(action.get("ref") or "").strip().lower()
    if op not in VALID_OPS or not re.fullmatch(r"e\d+", ref):
        return None
    return {
        "op": op,
        "ref": ref,
        "value": _normalize_text(action.get("value")),
    }
