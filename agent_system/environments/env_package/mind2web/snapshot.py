from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Dict, Iterable, List, Mapping, Optional


INTERACTIVE_ROLES = {
    "button",
    "checkbox",
    "combobox",
    "link",
    "menuitem",
    "option",
    "radio",
    "searchbox",
    "slider",
    "spinbutton",
    "switch",
    "tab",
    "textbox",
}

TAG_ROLE_MAP = {
    "a": "link",
    "button": "button",
    "select": "combobox",
    "option": "option",
    "textarea": "textbox",
}

INPUT_TYPE_ROLE_MAP = {
    "button": "button",
    "checkbox": "checkbox",
    "email": "textbox",
    "password": "textbox",
    "radio": "radio",
    "search": "searchbox",
    "submit": "button",
    "text": "textbox",
}

MEANINGLESS_VALUES = {"", "true", "false", "null", "undefined", "none"}
NAME_ATTRIBUTE_PRIORITY = [
    "aria-label",
    "aria-description",
    "label",
    "title",
    "placeholder",
    "name",
    "text_value",
    "input_value",
    "value",
]
DETAIL_ATTRIBUTE_PRIORITY = [
    "placeholder",
    "value",
    "input_value",
    "text_value",
    "title",
    "aria-label",
    "type",
]
DEFAULT_MAX_SNAPSHOT_LINES = 300
DEFAULT_MAX_SNAPSHOT_CHARS = 28000


@dataclass
class CompactElement:
    ref: str
    backend_node_id: str
    role: str
    name: str
    tag: str
    details: List[str]
    search_text: str
    nth: Optional[int] = None


@dataclass
class CompactSnapshot:
    snapshot_text: str
    elements: List[CompactElement]
    html_field_used: str
    used_raw_fallback: bool
    fallback_tree_repr: str = ""


class DomNode:
    def __init__(self, tag: str, attrs: Dict[str, str], parent: Optional["DomNode"] = None):
        self.tag = tag.lower()
        self.attrs = {_normalize_attr_name(key): value for key, value in attrs.items()}
        self.parent = parent
        self.children: List["DomNode"] = []
        self.text_parts: List[str] = []

    def append_text(self, text: str) -> None:
        stripped = " ".join(text.split())
        if stripped:
            self.text_parts.append(stripped)

    def add_child(self, child: "DomNode") -> None:
        self.children.append(child)

    @property
    def text_content(self) -> str:
        parts = list(self.text_parts)
        for child in self.children:
            child_text = child.text_content
            if child_text:
                parts.append(child_text)
        return " ".join(part for part in parts if part).strip()

    def iter_nodes(self) -> Iterable["DomNode"]:
        for child in self.children:
            yield child
            yield from child.iter_nodes()


class _DomTreeParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = DomNode("document", {})
        self._stack: List[DomNode] = [self.root]

    def handle_starttag(self, tag: str, attrs):
        node = DomNode(tag, dict(attrs), parent=self._stack[-1])
        self._stack[-1].add_child(node)
        self._stack.append(node)

    def handle_startendtag(self, tag: str, attrs):
        node = DomNode(tag, dict(attrs), parent=self._stack[-1])
        self._stack[-1].add_child(node)

    def handle_endtag(self, tag: str):
        if len(self._stack) > 1:
            self._stack.pop()

    def handle_data(self, data: str):
        self._stack[-1].append_text(data)


def _normalize_attr_name(name: str) -> str:
    return str(name or "").strip().lower().replace("_", "-")


def _meaningful_value(value: Any) -> str:
    text = " ".join(str(value or "").split())
    if text.lower() in MEANINGLESS_VALUES:
        return ""
    return text


def _get_attr(node: DomNode, *names: str) -> str:
    for name in names:
        value = node.attrs.get(_normalize_attr_name(name), "")
        text = _meaningful_value(value)
        if text:
            return text
    return ""


def _backend_node_id(node: DomNode) -> str:
    return _get_attr(node, "backend_node_id", "backend-node-id", "data-backend-node-id", "node_id", "node-id")


def _is_truthy_attr(value: str) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes"}


def _infer_role(node: DomNode) -> str:
    explicit_role = _get_attr(node, "role", "aria-role", "aria_role")
    if explicit_role.lower() in INTERACTIVE_ROLES:
        return explicit_role.lower()

    if node.tag == "input":
        input_type = _get_attr(node, "type").lower()
        if input_type == "hidden":
            return ""
        if input_type in INPUT_TYPE_ROLE_MAP:
            return INPUT_TYPE_ROLE_MAP[input_type]

    if node.tag in TAG_ROLE_MAP:
        return TAG_ROLE_MAP[node.tag]

    if _is_truthy_attr(_get_attr(node, "is_clickable")):
        return "button"
    if _meaningful_value(node.attrs.get("onclick")):
        return "button"
    if _meaningful_value(node.attrs.get("tabindex")):
        return "button"
    return ""


def _extract_name(node: DomNode) -> str:
    seen = set()
    for attr_name in NAME_ATTRIBUTE_PRIORITY:
        text = _get_attr(node, attr_name)
        lowered = text.lower()
        if text and lowered not in seen:
            seen.add(lowered)
            return text

    text = _meaningful_value(node.text_content)
    if text and text.lower() not in seen:
        return text
    return ""


def _extract_details(node: DomNode, name: str) -> List[str]:
    details: List[str] = []
    seen = {name.lower()} if name else set()
    for attr_name in DETAIL_ATTRIBUTE_PRIORITY:
        value = _get_attr(node, attr_name)
        lowered = value.lower()
        if not value or lowered in seen:
            continue
        seen.add(lowered)
        details.append(f'{attr_name.replace("-", "_")}="{value}"')
        if len(details) >= 3:
            break
    return details


def _build_search_text(role: str, name: str, tag: str, details: Iterable[str]) -> str:
    parts = [role, name, tag]
    parts.extend(details)
    return " ".join(part for part in parts if part).strip()


def choose_html_field(action: Mapping[str, Any]) -> str:
    if action.get("pos_candidates"):
        return "cleaned_html"
    return "raw_html"


def _parse_html(html: str) -> DomNode:
    parser = _DomTreeParser()
    parser.feed(html or "")
    parser.close()
    return parser.root


def _candidate_backend_ids(action: Mapping[str, Any]) -> set[str]:
    ids = set()
    for candidate in action.get("pos_candidates") or []:
        backend_id = str(candidate.get("backend_node_id") or "").strip()
        if backend_id:
            ids.add(backend_id)
    return ids


def _assign_nth(elements: List[CompactElement]) -> None:
    counts: Dict[tuple[str, str], int] = {}
    totals: Dict[tuple[str, str], int] = {}
    for element in elements:
        key = (element.role.lower(), element.name.lower())
        totals[key] = totals.get(key, 0) + 1
    for element in elements:
        key = (element.role.lower(), element.name.lower())
        if totals.get(key, 0) <= 1:
            continue
        counts[key] = counts.get(key, 0) + 1
        element.nth = counts[key]


def _format_element_line(element: CompactElement) -> str:
    name_part = f' "{element.name}"' if element.name else ""
    nth_part = f" [nth={element.nth}]" if element.nth is not None else ""
    detail_part = f" {' '.join(element.details)}" if element.details else ""
    return f"- {element.role}{name_part} [ref={element.ref}]{nth_part}{detail_part}"


def _renumber_elements(elements: List[CompactElement]) -> List[CompactElement]:
    renumbered: List[CompactElement] = []
    for idx, element in enumerate(elements, start=1):
        renumbered.append(
            CompactElement(
                ref=f"e{idx}",
                backend_node_id=element.backend_node_id,
                role=element.role,
                name=element.name,
                tag=element.tag,
                details=list(element.details),
                search_text=element.search_text,
                nth=element.nth,
            )
        )
    return renumbered


def _truncate_elements(
    elements: List[CompactElement],
    positive_candidate_ids: set[str],
    max_lines: int,
    max_chars: int,
) -> tuple[List[CompactElement], int]:
    if max_lines <= 0 or max_chars <= 0:
        return elements, 0

    lines = [_format_element_line(element) for element in elements]
    total_chars = sum(len(line) + 1 for line in lines)
    if len(elements) <= max_lines and total_chars <= max_chars:
        return elements, 0

    keep_indices = {
        idx
        for idx, element in enumerate(elements)
        if element.backend_node_id and element.backend_node_id in positive_candidate_ids
    }
    kept_chars = sum(len(lines[idx]) + 1 for idx in keep_indices)
    kept_count = len(keep_indices)

    for idx, line in enumerate(lines):
        if idx in keep_indices:
            continue
        if kept_count >= max_lines:
            break
        line_cost = len(line) + 1
        if kept_count > 0 and kept_chars + line_cost > max_chars:
            break
        keep_indices.add(idx)
        kept_chars += line_cost
        kept_count += 1

    kept_elements = [element for idx, element in enumerate(elements) if idx in keep_indices]
    kept_elements = _renumber_elements(kept_elements)
    omitted_count = len(elements) - len(kept_elements)
    return kept_elements, omitted_count


def _tree_repr(node: DomNode, depth: int = 0, lines: Optional[List[str]] = None) -> List[str]:
    if lines is None:
        lines = []
    if node.tag != "document":
        text = _meaningful_value(node.text_content)
        suffix = f' "{text}"' if text else ""
        lines.append(f'{"  " * depth}{node.tag}{suffix}')
    for child in node.children:
        _tree_repr(child, depth + (0 if node.tag == "document" else 1), lines)
    return lines


def _snapshot_from_html(html: str, positive_candidate_ids: set[str]) -> tuple[List[CompactElement], str]:
    root = _parse_html(html)
    elements: List[CompactElement] = []

    for node in root.iter_nodes():
        backend_node_id = _backend_node_id(node)
        role = _infer_role(node)
        force_include = backend_node_id in positive_candidate_ids if backend_node_id else False
        if not role and not force_include:
            continue

        display_role = role or node.tag or "element"
        name = _extract_name(node)
        details = _extract_details(node, name)
        elements.append(
            CompactElement(
                ref=f"e{len(elements) + 1}",
                backend_node_id=backend_node_id,
                role=display_role,
                name=name,
                tag=node.tag,
                details=details,
                search_text=_build_search_text(display_role, name, node.tag, details),
            )
        )

    if elements:
        _assign_nth(elements)
        return elements, "\n".join(_format_element_line(element) for element in elements)

    tree_lines = _tree_repr(root)
    fallback = "\n".join(tree_lines)
    fallback = fallback[:2000]
    snapshot_text = "(no interactive elements)"
    if fallback:
        snapshot_text = f"{snapshot_text}\n{fallback}"
    return [], snapshot_text


def build_openclaw_style_snapshot(
    action: Mapping[str, Any],
    max_lines: int = DEFAULT_MAX_SNAPSHOT_LINES,
    max_chars: int = DEFAULT_MAX_SNAPSHOT_CHARS,
) -> CompactSnapshot:
    primary_field = choose_html_field(action)
    positive_candidate_ids = _candidate_backend_ids(action)
    primary_html = str(action.get(primary_field) or "")
    if not primary_html:
        alternate_field = "cleaned_html" if primary_field == "raw_html" else "raw_html"
        alternate_html = str(action.get(alternate_field) or "")
        if alternate_html:
            primary_field = alternate_field
            primary_html = alternate_html
    elements, snapshot_text = _snapshot_from_html(primary_html, positive_candidate_ids)
    used_raw_fallback = False
    html_field_used = primary_field

    if not elements and primary_field != "raw_html":
        raw_html = str(action.get("raw_html") or "")
        if raw_html:
            elements, snapshot_text = _snapshot_from_html(raw_html, positive_candidate_ids)
            used_raw_fallback = bool(elements)
            if elements:
                html_field_used = "raw_html"

    if elements:
        elements, omitted_count = _truncate_elements(elements, positive_candidate_ids, max_lines=max_lines, max_chars=max_chars)
        snapshot_text = "\n".join(_format_element_line(element) for element in elements)
        if omitted_count > 0:
            snapshot_text = f"{snapshot_text}\n... {omitted_count} more interactive elements omitted ..."

    fallback_tree_repr = ""
    if snapshot_text.startswith("(no interactive elements)"):
        fallback_tree_repr = snapshot_text

    return CompactSnapshot(
        snapshot_text=snapshot_text,
        elements=elements,
        html_field_used=html_field_used,
        used_raw_fallback=used_raw_fallback,
        fallback_tree_repr=fallback_tree_repr,
    )
