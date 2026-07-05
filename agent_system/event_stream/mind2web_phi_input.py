from __future__ import annotations

import difflib
import json
import re
from typing import Any, Dict, Mapping, Optional, Tuple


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


def _normalize_html_text(html: str) -> str:
    text = str(html or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


_BACKEND_NODE_ID_RE = re.compile(r'\s*backend_node_id\s*=\s*"[^"]*"', re.IGNORECASE)


def _strip_backend_node_id(html: str) -> str:
    """Remove ``backend_node_id`` attributes from HTML.

    These are internal tracking IDs added by the Mind2Web data pipeline
    and carry no semantic meaning for phi's delta-extraction task.
    """
    return _BACKEND_NODE_ID_RE.sub("", html)


def _extract_clean_html(observation: Any) -> str:
    """Extract and clean HTML for phi comparison.

    Extracts ``cleaned_html`` from *observation*, applies candidate-window
    focusing, and strips ``backend_node_id`` noise.  No truncation is
    applied so the full HTML is available for diffing.
    """
    parsed = _as_mapping(observation)
    if parsed:
        direct_html = parsed.get("cleaned_html")
        if direct_html not in (None, ""):
            windowed = _candidate_window_html(parsed, str(direct_html))
            return _strip_backend_node_id(windowed)

        context_html = _html_context_snippets(parsed)
        if context_html:
            return _strip_backend_node_id(context_html)

        for nested_key in ("o_t", "observation", "obs", "state", "after_observation", "next_observation"):
            nested = parsed.get(nested_key)
            if nested not in (None, ""):
                nested_html = _extract_clean_html(nested)
                if nested_html:
                    return nested_html

        return _strip_backend_node_id(json.dumps(parsed, ensure_ascii=False, sort_keys=True))

    if observation is None:
        return ""
    return _strip_backend_node_id(str(observation))


def _diff_html_windows(
    before_html: str,
    after_html: str,
    max_chars: int = 8192,
    context_chars: int = 300,
) -> Tuple[str, str]:
    """Extract only the regions where before/after HTML differ.

    Uses :func:`difflib.SequenceMatcher` to find changed blocks, then
    keeps those blocks with surrounding context.  Long unchanged
    stretches are collapsed to short markers so the model only sees
    relevant content.

    Returns ``(before_focused, after_focused)`` ready for the phi prompt.
    """
    before_html = _normalize_html_text(before_html)
    after_html = _normalize_html_text(after_html)

    if not before_html or not after_html:
        return (
            _truncate_middle(before_html, max_chars) if before_html else "",
            _truncate_middle(after_html, max_chars) if after_html else "",
        )

    if before_html == after_html:
        return (
            _truncate_middle(before_html, min(max_chars, 512)),
            _truncate_middle(after_html, min(max_chars, 512)),
        )

    matcher = difflib.SequenceMatcher(None, before_html, after_html)
    opcodes = matcher.get_opcodes()

    before_parts: list[str] = []
    after_parts: list[str] = []
    last_was_skip = False

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            equal_len = i2 - i1
            if equal_len > context_chars * 4:
                if before_parts and not last_was_skip:
                    before_parts.append(f"\n<!-- {equal_len} chars unchanged -->\n")
                    after_parts.append(f"\n<!-- {equal_len} chars unchanged -->\n")
                    last_was_skip = True
            elif equal_len > 0:
                last_was_skip = False
                before_parts.append(before_html[i1:i2])
                after_parts.append(after_html[j1:j2])
        elif tag in ("replace", "delete"):
            last_was_skip = False
            ctx_start = max(0, i1 - context_chars)
            ctx_end = min(len(before_html), i2 + context_chars)
            before_parts.append(before_html[ctx_start:ctx_end])
        if tag in ("replace", "insert"):
            last_was_skip = False
            ctx_start = max(0, j1 - context_chars)
            ctx_end = min(len(after_html), j2 + context_chars)
            after_parts.append(after_html[ctx_start:ctx_end])

    before_result = "".join(before_parts) if before_parts else before_html[:max_chars]
    after_result = "".join(after_parts) if after_parts else after_html[:max_chars]

    # If still too long, keep the middle (where content changes live)
    before_result = _truncate_middle(before_result, max_chars)
    after_result = _truncate_middle(after_result, max_chars)

    return before_result, after_result


def _truncate_middle(text: str, max_chars: int) -> str:
    """Truncate *text* by keeping the middle portion.

    Keeps the middle where web-page content changes typically occur,
    rather than head + tail which captures only header/footer noise.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    start = (len(text) - max_chars) // 2
    return text[start : start + max_chars]


def build_mind2web_phi_event(
    *,
    before_observation: Any,
    action: Any,
    after_observation: Any,
) -> Dict[str, Any]:
    before_raw = _extract_clean_html(before_observation)
    after_raw = _extract_clean_html(after_observation)
    before_html, after_html = _diff_html_windows(before_raw, after_raw)
    return {
        "before_clean_html": before_html,
        "action": normalize_mind2web_action(action),
        "after_clean_html": after_html,
    }


def is_mind2web_phi_event(value: Any) -> bool:
    parsed = _as_mapping(value)
    return {"before_clean_html", "action", "after_clean_html"}.issubset(parsed)
