from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from typing import Any, Dict, Iterable, List, Mapping, Optional


SCHEMA_VERSION = "mind2web_observation_summary.v1"
DELTA_SCHEMA_VERSION = "mind2web_summary_delta.v1"

LABEL_ATTRS = (
    "title",
    "aria-label",
    "aria_label",
    "name",
    "placeholder",
    "value",
    "text",
    "alt",
)

GENERIC_CTA_LABELS = {
    "apply",
    "back",
    "buy",
    "cancel",
    "checkout",
    "close",
    "contact",
    "contact us",
    "continue",
    "custom order",
    "demo drive",
    "details",
    "find",
    "find us",
    "get started",
    "learn more",
    "login",
    "menu",
    "next",
    "ok",
    "order",
    "save",
    "search",
    "select",
    "shop",
    "sign in",
    "submit",
}

NAV_TERMS = {
    "account",
    "cart",
    "commercial energy",
    "cybertruck",
    "insurance",
    "menu",
    "model 3",
    "model s",
    "model x",
    "model y",
    "powerwall",
    "roadster",
    "semi",
    "shop",
    "solar panels",
    "solar roof",
    "support",
    "utilities",
}


def summarize_mind2web_observation(observation: Any, max_text_chars: int = 320) -> Dict[str, Any]:
    payload = _parse_observation(observation)
    target = _as_mapping(payload.get("chosen_target"))
    operation_hint = _as_mapping(payload.get("operation_hint"))
    focus_label = _candidate_label(target)
    focus_kind = _focus_kind(target)
    focal = _find_focal_context(payload, target)
    focal_snippet = str(focal.get("snippet") or "")
    local_snippet = _snippet_window_around_target(focal_snippet, str(target.get("backend_node_id") or ""))
    parsed = _parse_snippet(local_snippet)
    parsed_text = _normalize_text(parsed["text"])
    focus_window = _local_text_window(parsed_text, focus_label, None)

    candidates = _candidate_list(payload.get("positive_candidates")) + _candidate_list(payload.get("negative_candidates"))
    landmarks = _extract_landmarks(candidates, parsed)
    page_topic = _extract_page_topic(parsed, focus_window, focus_label) or _extract_page_topic(parsed, parsed_text, focus_label)
    local_text = _local_text_window(parsed_text, focus_label, page_topic)
    focal_text = _truncate(local_text, max_text_chars)
    flags = _state_flags(candidates, parsed, local_text, focus_label, landmarks)
    global_nav_items = _extract_global_nav_items(candidates)
    visible_ctas = _extract_visible_ctas(
        parsed,
        candidates,
        focus_label,
        local_text,
        allow_global_nav=flags.get("menu_open", False) or (focus_label or "").strip().lower() == "menu",
    )
    active_nav = _active_nav(focus_label, flags, page_topic)

    return {
        "schema": SCHEMA_VERSION,
        "surface_state": _surface_state(focus_label, page_topic, landmarks, flags, focal_text),
        "action_op": _normalize_op(operation_hint.get("op")),
        "typed_value": _meaningful(operation_hint.get("value")) or None,
        "focus_label": focus_label or None,
        "focus_kind": focus_kind or None,
        "page_topic": page_topic,
        "active_nav": active_nav,
        "visible_ctas": visible_ctas,
        "global_nav_items": global_nav_items,
        "landmarks": landmarks,
        "state_flags": flags,
        "anchors": _anchors(focus_label, page_topic, visible_ctas, parsed),
        "focal_text": focal_text,
    }


def diff_mind2web_summaries(previous: Mapping[str, Any], current: Mapping[str, Any]) -> Dict[str, Any]:
    updates: Dict[str, Dict[str, Any]] = {}
    changed_keys: List[str] = []
    keys = (
        "surface_state",
        "action_op",
        "typed_value",
        "focus_label",
        "focus_kind",
        "page_topic",
        "active_nav",
        "visible_ctas",
        "global_nav_items",
        "landmarks",
        "anchors",
    )
    for key in keys:
        old = previous.get(key)
        new = current.get(key)
        if old != new:
            updates[key] = {"old": old, "new": new}
            changed_keys.append(key)

    old_flags = _as_mapping(previous.get("state_flags"))
    new_flags = _as_mapping(current.get("state_flags"))
    for flag in sorted(set(old_flags) | set(new_flags)):
        old = old_flags.get(flag)
        new = new_flags.get(flag)
        if old != new:
            updates[f"state_flags.{flag}"] = {"old": old, "new": new}
            if "state_flags" not in changed_keys:
                changed_keys.append("state_flags")

    return {
        "schema": DELTA_SCHEMA_VERSION,
        "changed_keys": changed_keys,
        "updates": updates,
    }


class _SnippetParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text_parts: List[str] = []
        self.element_labels: List[str] = []
        self.heading_texts: List[str] = []
        self.block_texts: List[str] = []
        self.tags: List[str] = []
        self.attr_values: List[str] = []
        self._stack: List[Dict[str, Any]] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        attrs_map = {_normalize_attr_name(k): str(v or "") for k, v in attrs}
        tag = tag.lower()
        self.tags.append(tag)
        self.attr_values.extend(value for value in attrs_map.values() if value)
        self._stack.append({"tag": tag, "attrs": attrs_map, "text": []})

    def handle_startendtag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        attrs_map = {_normalize_attr_name(k): str(v or "") for k, v in attrs}
        tag = tag.lower()
        self.tags.append(tag)
        self.attr_values.extend(value for value in attrs_map.values() if value)
        self._finish_element({"tag": tag, "attrs": attrs_map, "text": []})

    def handle_endtag(self, tag: str) -> None:
        if not self._stack:
            return
        element = self._stack.pop()
        self._finish_element(element)

    def handle_data(self, data: str) -> None:
        text = _normalize_text(data)
        if not text:
            return
        self.text_parts.append(text)
        if self._stack:
            self._stack[-1]["text"].append(text)

    def close(self) -> None:
        super().close()
        while self._stack:
            self._finish_element(self._stack.pop())

    def _finish_element(self, element: Mapping[str, Any]) -> None:
        tag = str(element.get("tag") or "").lower()
        attrs = _as_mapping(element.get("attrs"))
        text = _normalize_text(" ".join(element.get("text") or []))
        label = _first_label(attrs, fallback=text)
        if tag in {"h1", "h2", "h3", "h4"} and text:
            _append_unique(self.heading_texts, text)
        if tag in {"main", "section", "article", "form", "dialog"} and text:
            _append_unique(self.block_texts, text)
        if _is_interactive_tag(tag, attrs) and label:
            _append_unique(self.element_labels, label)


def _parse_observation(observation: Any) -> Dict[str, Any]:
    if isinstance(observation, Mapping):
        return dict(observation)
    if isinstance(observation, str):
        try:
            parsed = json.loads(observation)
        except Exception:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def _parse_snippet(snippet: str) -> Dict[str, Any]:
    parser = _SnippetParser()
    try:
        parser.feed(snippet or "")
        parser.close()
    except Exception:
        text = _strip_html(snippet)
        return {"text": text, "element_labels": [], "heading_texts": [], "tags": [], "attr_values": []}
    return {
        "text": _clean_partial_tag_artifacts(_normalize_text(" ".join(parser.text_parts))),
        "element_labels": parser.element_labels,
        "heading_texts": parser.heading_texts,
        "block_texts": parser.block_texts,
        "tags": parser.tags,
        "attr_values": parser.attr_values,
    }


def _find_focal_context(payload: Mapping[str, Any], target: Mapping[str, Any]) -> Dict[str, Any]:
    target_id = str(target.get("backend_node_id") or "").strip()
    contexts = payload.get("html_context") or []
    if isinstance(contexts, list):
        for item in contexts:
            if isinstance(item, Mapping) and str(item.get("backend_node_id") or "").strip() == target_id:
                return dict(item)
        for item in contexts:
            if isinstance(item, Mapping):
                return dict(item)
    return {}


def _candidate_list(value: Any) -> List[Mapping[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _candidate_label(candidate: Mapping[str, Any]) -> str:
    attrs = _as_mapping(candidate.get("attributes"))
    return _first_label(attrs)


def _first_label(attrs: Mapping[str, Any], fallback: str = "") -> str:
    for attr in LABEL_ATTRS:
        value = _meaningful(attrs.get(_normalize_attr_name(attr)))
        if value:
            return value
    return _meaningful(fallback)


def _focus_kind(candidate: Mapping[str, Any]) -> str:
    tag = str(candidate.get("tag") or "").strip().lower()
    attrs = _as_mapping(candidate.get("attributes"))
    if tag == "a":
        return "link"
    if tag == "button":
        return "button"
    if tag == "select":
        return "combobox"
    if tag == "option":
        return "option"
    if tag == "textarea":
        return "textbox"
    if tag == "input":
        input_type = str(attrs.get("type") or "text").lower()
        if input_type == "search":
            return "searchbox"
        if input_type in {"button", "submit"}:
            return "button"
        if input_type in {"checkbox", "radio"}:
            return input_type
        return "textbox"
    if _truthy(attrs.get("is-clickable") or attrs.get("is_clickable")):
        return "button"
    return tag


def _extract_landmarks(candidates: Iterable[Mapping[str, Any]], parsed: Mapping[str, Any]) -> List[str]:
    candidate_joined = " ".join(
        " ".join(str(v or "") for v in _as_mapping(candidate.get("attributes")).values())
        + " "
        + str(candidate.get("tag") or "")
        for candidate in candidates
    ).lower()
    joined = " ".join(
        str(part or "").lower()
        for part in [
            " ".join(parsed.get("tags") or []),
            " ".join(parsed.get("attr_values") or []),
            candidate_joined,
        ]
    )
    landmarks: List[str] = []
    checks = [
        ("header", ("header", "site-header", "top")),
        ("navigation", ("nav", "navbar", "site-nav")),
        ("global_menu", ("global-menu", "menu")),
        ("footer", ("footer",)),
        ("form", ("form",)),
        ("search", ("search",)),
        ("main_content", ("main", "content", "section")),
    ]
    for name, needles in checks:
        if any(needle in joined for needle in needles):
            landmarks.append(name)
    if "dialog" in set(parsed.get("tags") or []) or any(needle in candidate_joined for needle in ("modal", "popup", "aria-modal")):
        landmarks.append("dialog")
    return landmarks


def _extract_page_topic(parsed: Mapping[str, Any], focal_text: str, focus_label: str) -> Optional[str]:
    for heading in parsed.get("heading_texts") or []:
        heading = _meaningful(heading)
        if heading and not _is_generic_label(heading, focus_label):
            return heading

    for block_text in parsed.get("block_texts") or []:
        topic = _topic_before_colon(block_text)
        if topic and not _is_generic_label(topic, focus_label):
            return topic

    topic = _topic_before_colon(focal_text)
    if topic and not _is_generic_label(topic, focus_label):
        return topic
    return None


def _extract_visible_ctas(
    parsed: Mapping[str, Any],
    candidates: Iterable[Mapping[str, Any]],
    focus_label: str,
    local_text: str,
    allow_global_nav: bool,
) -> List[str]:
    labels: List[str] = []
    for label in [focus_label, *(parsed.get("element_labels") or [])]:
        if _is_modal_control_label(label) and _normalize_label(label) != _normalize_label(focus_label):
            continue
        if label != focus_label and not _label_in_text(label, local_text):
            continue
        _append_unique(labels, label)
    for candidate in candidates:
        if _candidate_is_interactive(candidate):
            label = _candidate_label(candidate)
            if not _label_in_text(label, local_text):
                continue
            if not allow_global_nav and _candidate_is_global_nav(candidate):
                continue
            if _is_modal_control_label(label) and _normalize_label(label) != _normalize_label(focus_label):
                continue
            _append_unique(labels, label)
    return [_clean_short_label(label) for label in labels if _clean_short_label(label)][:8]


def _extract_global_nav_items(candidates: Iterable[Mapping[str, Any]]) -> List[str]:
    labels: List[str] = []
    for candidate in candidates:
        if not _candidate_is_interactive(candidate) or not _candidate_is_global_nav(candidate):
            continue
        _append_unique(labels, _candidate_label(candidate))
    return labels[:12]


def _state_flags(
    candidates: Iterable[Mapping[str, Any]],
    parsed: Mapping[str, Any],
    focal_text: str,
    focus_label: str,
    landmarks: Iterable[str],
) -> Dict[str, bool]:
    joined = " ".join(
        [
            focal_text.lower(),
            " ".join(parsed.get("tags") or []).lower(),
            " ".join(parsed.get("attr_values") or []).lower(),
            " ".join(str(_as_mapping(candidate.get("attributes"))).lower() for candidate in candidates),
        ]
    )
    focus = (focus_label or "").strip().lower()
    nav_hit_count = sum(1 for term in NAV_TERMS if term in focal_text.lower())
    menu_open = focus != "menu" and nav_hit_count >= 4
    return {
        "menu_open": bool(menu_open),
        "has_form": "form" in joined or "input" in parsed.get("tags", []),
        "has_search": "search" in joined,
        "has_dialog": "dialog" in set(landmarks),
    }


def _surface_state(
    focus_label: str,
    page_topic: Optional[str],
    landmarks: Iterable[str],
    flags: Mapping[str, bool],
    focal_text: str,
) -> str:
    landmark_set = set(landmarks)
    if flags.get("has_dialog"):
        return "dialog"
    if flags.get("menu_open"):
        return "navigation_menu"
    if flags.get("has_form"):
        return "form"
    if flags.get("has_search"):
        return "search"
    if (focus_label or "").strip().lower() == "menu":
        return "navigation_header"
    if page_topic or len(focal_text) > 120:
        return "content_section"
    if "header" in landmark_set or "navigation" in landmark_set:
        return "navigation"
    return "page_region"


def _active_nav(focus_label: str, flags: Mapping[str, bool], page_topic: Optional[str]) -> Optional[str]:
    if flags.get("menu_open") and focus_label:
        return focus_label
    if focus_label and not page_topic and not _is_generic_label(focus_label, ""):
        return focus_label
    return None


def _anchors(focus_label: str, page_topic: Optional[str], visible_ctas: Iterable[str], parsed: Mapping[str, Any]) -> List[str]:
    anchors: List[str] = []
    for value in [page_topic, focus_label, *visible_ctas, *(parsed.get("heading_texts") or [])]:
        _append_unique(anchors, value)
    return anchors[:8]


def _candidate_is_interactive(candidate: Mapping[str, Any]) -> bool:
    tag = str(candidate.get("tag") or "").lower()
    attrs = _as_mapping(candidate.get("attributes"))
    return _is_interactive_tag(tag, attrs)


def _is_interactive_tag(tag: str, attrs: Mapping[str, Any]) -> bool:
    if tag in {"a", "button", "input", "select", "textarea", "option"}:
        return True
    role = str(attrs.get("role") or attrs.get("aria-role") or "").lower()
    if role in {"button", "checkbox", "combobox", "link", "option", "radio", "searchbox", "textbox"}:
        return True
    return _truthy(attrs.get("is-clickable") or attrs.get("is_clickable"))


def _candidate_is_global_nav(candidate: Mapping[str, Any]) -> bool:
    attrs = _as_mapping(candidate.get("attributes"))
    joined = " ".join(str(value or "") for value in attrs.values()).lower()
    if any(token in joined for token in ("site-header", "site-nav", "global-menu", "navbar", "navigation")):
        return True
    rect = _parse_bounding_box(attrs.get("bounding-box-rect") or attrs.get("bounding_box_rect"))
    return bool(rect and rect[1] <= 160)


def _parse_bounding_box(value: Any) -> Optional[tuple[float, float, float, float]]:
    parts = [part.strip() for part in str(value or "").split(",")]
    if len(parts) != 4:
        return None
    try:
        return tuple(float(part) for part in parts)  # type: ignore[return-value]
    except ValueError:
        return None


def _snippet_window_around_target(snippet: str, backend_node_id: str, chars_before: int = 1200, chars_after: int = 1200) -> str:
    if not snippet or not backend_node_id:
        return snippet
    marker = f'backend_node_id="{backend_node_id}"'
    marker_pos = snippet.find(marker)
    if marker_pos < 0:
        return snippet
    start = max(0, marker_pos - chars_before)
    end = min(len(snippet), marker_pos + len(marker) + chars_after)
    return snippet[start:end]


def _local_text_window(text: str, focus_label: str, page_topic: Optional[str], chars_before: int = 500, chars_after: int = 500) -> str:
    normalized = _normalize_text(text)
    if not normalized:
        return ""
    topic_text = _meaningful(page_topic)
    if topic_text:
        pos = normalized.lower().find(topic_text.lower())
        if pos >= 0:
            end = min(len(normalized), pos + len(topic_text) + chars_after)
            return normalized[pos:end].strip()
    focus_text = _meaningful(focus_label)
    if focus_text:
        pos = normalized.lower().rfind(focus_text.lower())
        if pos >= 0:
            start = max(0, pos - chars_before)
            end = min(len(normalized), pos + len(focus_text) + chars_after)
            return normalized[start:end].strip()
    return normalized


def _clean_topic_phrase(value: str) -> str:
    text = _meaningful(value)
    if not text:
        return ""
    tokens = text.split()
    if len(tokens) > 4:
        tokens = tokens[-4:]
    return _meaningful(" ".join(tokens))


def _topic_before_colon(value: str) -> str:
    colon_match = re.search(r"\b([A-Z][A-Za-z0-9&/\- ]{2,70})\s*(?::|\uFF1A)", value or "")
    if not colon_match:
        return ""
    return _clean_topic_phrase(colon_match.group(1))


def _label_in_text(label: Any, text: str) -> bool:
    label_norm = _normalize_label(label)
    if not label_norm:
        return False
    return label_norm in _normalize_label(text)


def _normalize_label(value: Any) -> str:
    return _normalize_text(value).lower()


def _is_modal_control_label(value: Any) -> bool:
    lowered = _normalize_label(value)
    return lowered in {"close", "close modal", "close dialog", "dismiss", "dismiss modal"}


def _normalize_op(value: Any) -> Optional[str]:
    text = _meaningful(value)
    return text.upper() if text else None


def _normalize_attr_name(name: str) -> str:
    return str(name or "").strip().lower().replace("_", "-")


def _normalize_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _meaningful(value: Any) -> str:
    text = _normalize_text(value)
    if text.lower() in {"", "none", "null", "undefined", "true", "false"}:
        return ""
    return text


def _as_mapping(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _truthy(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes"}


def _append_unique(values: List[str], value: Any) -> None:
    text = _clean_short_label(_meaningful(value))
    if not text:
        return
    if text.lower() not in {item.lower() for item in values}:
        values.append(text)


def _clean_short_label(value: str) -> str:
    text = _normalize_text(value)
    if not text or len(text) > 80:
        return ""
    return text


def _is_generic_label(value: str, focus_label: str) -> bool:
    lowered = value.strip().lower()
    return lowered in GENERIC_CTA_LABELS or lowered == (focus_label or "").strip().lower()


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip()


def _strip_html(value: str) -> str:
    return _clean_partial_tag_artifacts(_normalize_text(re.sub(r"<[^>]+>", " ", value or "")))


def _clean_partial_tag_artifacts(value: str) -> str:
    text = _normalize_text(value)
    text = re.sub(
        r"\b/?[A-Za-z][\w:-]*(?:\s+[\w:-]+=(?:\"[^\"]*\"|'[^']*'|[^\s<>]+))+\s*/?>",
        " ",
        text,
    )
    text = re.sub(r"<\s*/?[A-Za-z][^<>]{0,120}$", " ", text)
    return _normalize_text(text)
