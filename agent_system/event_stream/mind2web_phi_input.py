from __future__ import annotations

import json
import re
from typing import Any, Dict, Mapping, Optional


def _as_mapping(value: Any) -> Dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except Exception:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def _meaningful(value: Any) -> Optional[Any]:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


def extract_mind2web_clean_html(observation: Any, max_chars: int = 24576) -> str:
    parsed = _as_mapping(observation)
    if parsed:
        direct_html = parsed.get("cleaned_html")
        if direct_html not in (None, ""):
            return _truncate_html(_candidate_window_html(parsed, str(direct_html)), max_chars)

        context_html = _html_context_snippets(parsed)
        if context_html:
            return _truncate_html(context_html, max_chars)

        for nested_key in ("o_t", "observation", "obs", "state", "after_observation", "next_observation"):
            nested = parsed.get(nested_key)
            if nested not in (None, ""):
                nested_html = extract_mind2web_clean_html(nested, max_chars=max_chars)
                if nested_html:
                    return nested_html

        return _truncate_html(json.dumps(parsed, ensure_ascii=False, sort_keys=True), max_chars)

    if observation is None:
        return ""
    return _truncate_html(str(observation), max_chars)


def normalize_mind2web_action(action: Any) -> Dict[str, Any]:
    parsed = _as_mapping(action)
    if parsed:
        op = parsed.get("op") or parsed.get("action_type") or parsed.get("type") or parsed.get("operation")
        target = (
            parsed.get("target")
            or parsed.get("element")
            or parsed.get("candidate")
            or parsed.get("label")
            or parsed.get("ref")
        )
        value = parsed.get("value")
    else:
        text = "" if action is None else str(action)
        match = re.search(r"\b(CLICK|TYPE|SELECT|HOVER|PRESS|NAVIGATE|SCROLL|SUBMIT)\b", text, re.IGNORECASE)
        op = match.group(1) if match else ""
        target = text.strip() or None
        value = None

    op_text = str(op or "OTHER").strip().upper()
    return {
        "op": op_text or "OTHER",
        "target": _stringify_target(target),
        "value": _meaningful(value),
    }


def _stringify_target(target: Any) -> Optional[str]:
    if target is None:
        return None
    if isinstance(target, Mapping):
        parts = [
            target.get("tag"),
            target.get("title"),
            target.get("aria-label"),
            target.get("aria_label"),
            target.get("name"),
            target.get("placeholder"),
            target.get("text"),
            target.get("backend_node_id"),
            target.get("ref"),
        ]
        text = " ".join(str(part).strip() for part in parts if part not in (None, ""))
        return text or None
    text = str(target).strip()
    return text or None


def _html_context_snippets(payload: Mapping[str, Any]) -> str:
    contexts = payload.get("html_context") or []
    snippets = []
    if isinstance(contexts, list):
        for item in contexts:
            if isinstance(item, Mapping):
                snippet = item.get("snippet")
                if snippet not in (None, ""):
                    snippets.append(str(snippet))
    return "\n".join(snippets)


def _candidate_window_html(payload: Mapping[str, Any], html: str, window_chars: int = 1800) -> str:
    ids = _candidate_backend_ids(payload)
    if not ids:
        return html

    windows = []
    seen = set()
    for backend_id in ids:
        for marker in (
            f'backend_node_id="{backend_id}"',
            f"backend_node_id='{backend_id}'",
            f"backend_node_id={backend_id}",
            str(backend_id),
        ):
            pos = html.find(marker)
            if pos < 0:
                continue
            start = max(0, pos - window_chars // 2)
            end = min(len(html), pos + len(marker) + window_chars // 2)
            key = (start, end)
            if key not in seen:
                windows.append(html[start:end])
                seen.add(key)
            break

    return "\n".join(windows) if windows else html


def _candidate_backend_ids(payload: Mapping[str, Any]) -> list[str]:
    ids: list[str] = []
    for key in ("chosen_target", "target"):
        _append_backend_id(ids, payload.get(key))
    for key in ("positive_candidates", "pos_candidates", "negative_candidates", "neg_candidates"):
        values = payload.get(key) or []
        if isinstance(values, list):
            for item in values[:20]:
                _append_backend_id(ids, item)
    return ids


def _append_backend_id(ids: list[str], item: Any) -> None:
    if not isinstance(item, Mapping):
        return
    backend_id = item.get("backend_node_id")
    if backend_id in (None, ""):
        attrs = _as_mapping(item.get("attributes"))
        backend_id = attrs.get("backend_node_id")
    text = str(backend_id or "").strip()
    if text and text not in ids:
        ids.append(text)


def _truncate_html(html: str, max_chars: int) -> str:
    text = _normalize_html_text(html)
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    # Keep the middle of the text where web page changes are most likely,
    # rather than head+tail (which would drop main content area changes).
    start = (len(text) - max_chars) // 2
    return f"...[truncated before]...\n{text[start:start + max_chars]}\n...[truncated after]..."


def _normalize_html_text(html: str) -> str:
    text = str(html or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def build_mind2web_phi_event(
    *,
    before_observation: Any,
    action: Any,
    after_observation: Any,
) -> Dict[str, Any]:
    return {
        "before_clean_html": extract_mind2web_clean_html(before_observation),
        "action": normalize_mind2web_action(action),
        "after_clean_html": extract_mind2web_clean_html(after_observation),
    }


def is_mind2web_phi_event(value: Any) -> bool:
    parsed = _as_mapping(value)
    return {"before_clean_html", "action", "after_clean_html"}.issubset(parsed)
