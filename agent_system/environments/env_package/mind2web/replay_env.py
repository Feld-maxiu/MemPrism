from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from agent_system.environments.env_package.mind2web.data import load_task_from_metadata
from agent_system.environments.env_package.mind2web.snapshot import CompactSnapshot, build_openclaw_style_snapshot
from agent_system.environments.prompts.mind2web import build_mind2web_prompt


VALID_OPS = {"CLICK", "TYPE", "SELECT"}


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


def parse_model_action(text: str) -> Optional[Dict[str, Any]]:
    payload = _extract_action_payload(str(text or ""))
    if not payload:
        return None
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, Mapping):
        return None

    op = str(parsed.get("op") or "").strip().upper()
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
    }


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
        self.history: List[Dict[str, Any]] = []
        self._current_snapshot: Optional[CompactSnapshot] = None
        self._done = False

    def reset(self, index: int = 0):
        self.current_index = int(index)
        self.current_task = load_task_from_metadata(self.data_root, self.index_records[self.current_index]["metadata"])
        self.current_steps = list(self.current_task.get("actions") or [])
        self.current_step_idx = 0
        self.correct_steps = 0
        self.history = []
        self._done = False
        observation, info = self._build_current_observation()
        return observation, info

    def close(self) -> None:
        self._done = True

    def build_prompt(self) -> str:
        if self.current_task is None or self._current_snapshot is None:
            raise RuntimeError("Environment must be reset before building a prompt")
        history_text = self._format_history()
        include_history = bool(history_text)
        return build_mind2web_prompt(
            task_description=str(self.current_task.get("confirmed_task") or ""),
            current_observation=self._current_snapshot.snapshot_text,
            action_history=history_text,
            step_count=len(self.history),
            history_length=min(len(self.history), self.history_length),
            current_step=self.current_step_idx + 1,
            include_history=include_history,
        )

    def step(self, action: Optional[Mapping[str, Any] | str]):
        if self._done:
            raise RuntimeError("Episode is already done")
        if self.current_task is None:
            raise RuntimeError("Environment must be reset before stepping")

        parsed_action = parse_model_action(action) if isinstance(action, str) else _normalize_action_dict(action)
        step = self.current_steps[self.current_step_idx]
        gold_action = _gold_action(step)
        ref_map = {element.ref: element.backend_node_id for element in (self._current_snapshot.elements if self._current_snapshot else [])}

        parse_failed = parsed_action is None
        invalid_ref = bool(parsed_action and parsed_action["ref"] not in ref_map)
        op_match = bool(parsed_action and parsed_action["op"] == gold_action["op"])
        ref_match = bool(parsed_action and ref_map.get(parsed_action["ref"]) in set(gold_action["positive_backend_node_ids"]))
        value_match = True
        if gold_action["op"] in {"TYPE", "SELECT"}:
            value_match = bool(parsed_action and parsed_action.get("value") == gold_action.get("value"))

        is_correct = bool(parsed_action and op_match and ref_match and value_match)
        evaluated_step_idx = self.current_step_idx

        if is_correct:
            self.correct_steps += 1
            self.history.append(
                {
                    "observation": self._current_snapshot.snapshot_text if self._current_snapshot is not None else "",
                    "action": dict(parsed_action),
                }
            )
            self.current_step_idx += 1
            if self.current_step_idx >= len(self.current_steps):
                self._done = True
                return "", 1.0, True, self._build_step_info(
                    parsed_action,
                    gold_action,
                    evaluated_step_idx,
                    parse_failed=False,
                    invalid_ref=False,
                    is_correct=True,
                    won=True,
                )
            next_observation, _ = self._build_current_observation()
            return next_observation, 1.0, False, self._build_step_info(
                parsed_action,
                gold_action,
                evaluated_step_idx,
                parse_failed=False,
                invalid_ref=False,
                is_correct=True,
                won=False,
            )

        self._done = True
        return "", 0.0, True, self._build_step_info(
            parsed_action,
            gold_action,
            evaluated_step_idx,
            parse_failed=parse_failed,
            invalid_ref=invalid_ref,
            is_correct=False,
            won=False,
        )

    def _build_current_observation(self):
        step = self.current_steps[self.current_step_idx]
        snapshot = build_openclaw_style_snapshot(step)
        self._current_snapshot = snapshot
        info = {
            "trajectory_id": str(self.current_task.get("annotation_id") or self.index_records[self.current_index].get("id") or f"episode-{self.current_index}"),
            "split": str(self.index_records[self.current_index]["metadata"].get("split") or ""),
            "step_idx": self.current_step_idx,
            "gold_action": _gold_action(step),
            "snapshot": snapshot,
            "snapshot_dict": {
                "snapshot_text": snapshot.snapshot_text,
                "html_field_used": snapshot.html_field_used,
                "used_raw_fallback": snapshot.used_raw_fallback,
                "elements": [asdict(element) for element in snapshot.elements],
            },
            "prompt": self.build_prompt(),
        }
        return snapshot.snapshot_text, info

    def _format_history(self) -> str:
        if not self.history or self.history_length <= 0:
            return ""
        recent = self.history[-self.history_length :]
        start_index = len(self.history) - len(recent) + 1
        chunks = []
        for idx, entry in enumerate(recent, start=start_index):
            chunks.append(
                f"Observation {idx}: {entry['observation']}\n"
                f"Action {idx}: {json.dumps(entry['action'], ensure_ascii=False)}"
            )
        return "\n\n".join(chunks)

    def _build_step_info(
        self,
        parsed_action: Optional[Mapping[str, Any]],
        gold_action: Mapping[str, Any],
        evaluated_step_idx: int,
        parse_failed: bool,
        invalid_ref: bool,
        is_correct: bool,
        won: bool,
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
