#!/usr/bin/env python3
"""Render recent raw interaction history as an optical trace panel."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont


_FONT_SEARCH_PATHS: List[str] = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]

COLOR_BG = (255, 255, 255)
COLOR_TEXT = (35, 35, 35)
COLOR_MUTED = (105, 105, 105)
COLOR_BORDER = (222, 226, 230)
COLOR_HEADER = (55, 65, 81)
COLOR_STEP_BG = (247, 248, 250)
COLOR_FIELD_BG = (252, 252, 253)
COLOR_SEPARATOR = (210, 214, 220)
MAX_TRACE_WIDTH = 1280


@lru_cache(maxsize=8)
def _get_font(size: int) -> ImageFont.ImageFont:
    for path in _FONT_SEARCH_PATHS:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)


def _truncate(text: Any, max_chars: int) -> str:
    value = _to_text(text)
    if max_chars <= 0:
        return ""
    if len(value) <= max_chars:
        return value
    return value[:max_chars] + "..."


def _first_present(step: Dict[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in step and step.get(key) is not None:
            return step.get(key)
    return ""


def build_recent_trace_records(
    steps: Sequence[Dict[str, Any]],
    *,
    current_step: Optional[int] = None,
    step_count: int = 2,
    observation_keys: Sequence[str] = ("o_t", "observation"),
    action_keys: Sequence[str] = ("a_t", "reference_next_action", "action", "raw_action"),
    result_keys: Sequence[str] = ("y_t", "result"),
    field_labels: Tuple[str, str, str] = ("o_t", "a_t", "y_t"),
    observation_limit: int = 4096,
    action_limit: int = 4096,
    result_limit: int = 4096,
) -> List[Dict[str, Any]]:
    """Return the last ``step_count`` raw history records before current_step."""
    if step_count <= 0 or not steps:
        return []

    end = len(steps) if current_step is None else min(max(0, int(current_step)), len(steps))
    if end <= 0:
        return []

    start = max(0, end - int(step_count))
    records: List[Dict[str, Any]] = []
    for idx in range(start, end):
        step = steps[idx] or {}
        records.append(
            {
                "step": idx,
                "fields": [
                    (field_labels[0], _truncate(_first_present(step, observation_keys), observation_limit)),
                    (field_labels[1], _truncate(_first_present(step, action_keys), action_limit)),
                    (field_labels[2], _truncate(_first_present(step, result_keys), result_limit)),
                ],
            }
        )
    return records


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0]


def _line_height(draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont, pad: int = 2) -> int:
    bbox = draw.textbbox((0, 0), "Ag", font=font)
    return bbox[3] - bbox[1] + pad


def _break_long_word(
    draw: ImageDraw.ImageDraw,
    word: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    chunks: List[str] = []
    current = ""
    for char in word:
        trial = current + char
        if current and _text_width(draw, trial, font) > max_width:
            chunks.append(current)
            current = char
        else:
            current = trial
    if current:
        chunks.append(current)
    return chunks or [word]


def _wrap_paragraph(
    draw: ImageDraw.ImageDraw,
    paragraph: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    if not paragraph:
        return [""]

    lines: List[str] = []
    current = ""
    for word in paragraph.split(" "):
        pieces = [word]
        if _text_width(draw, word, font) > max_width:
            pieces = _break_long_word(draw, word, font, max_width)

        for piece in pieces:
            trial = piece if not current else current + " " + piece
            if current and _text_width(draw, trial, font) > max_width:
                lines.append(current)
                current = piece
            else:
                current = trial
    if current:
        lines.append(current)
    return lines or [""]


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    lines: List[str] = []
    paragraphs = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for paragraph in paragraphs:
        lines.extend(_wrap_paragraph(draw, paragraph.expandtabs(2), font, max_width))
    return lines or [""]


def _relative_step_label(distance_from_current: int) -> str:
    if distance_from_current <= 1:
        return "Previous Step"
    if distance_from_current == 2:
        return "Two Steps Ago"
    return f"{distance_from_current} Steps Ago"


def render_recent_trace_image(
    records: Sequence[Dict[str, Any]],
    *,
    width: int = 800,
    title: str = "RECENT FULL HISTORY",
) -> Optional[Image.Image]:
    """Render recent raw history records into a dense, readable PIL image."""
    if not records:
        return None

    width = min(MAX_TRACE_WIDTH, max(720, int(width)))
    pad_x = 14
    pad_y = 10
    body_x = pad_x + 12
    body_w = width - body_x - pad_x

    font_step = _get_font(18)
    font_body = _get_font(16)

    measure_img = Image.new("RGB", (width, 1), COLOR_BG)
    measure = ImageDraw.Draw(measure_img)
    step_line_h = _line_height(measure, font_step, pad=4)
    body_line_h = _line_height(measure, font_body, pad=3)

    layout: List[Dict[str, Any]] = []
    display_labels: List[str] = []
    total_h = pad_y
    display_records = list(records)
    total_records = len(display_records)
    for display_idx, record in enumerate(display_records):
        distance = total_records - display_idx
        lines: List[Tuple[str, Tuple[int, int, int], ImageFont.ImageFont, int]] = []
        step_label = _relative_step_label(distance)
        display_labels.append(step_label)
        lines.append((step_label, COLOR_HEADER, font_step, step_line_h))
        for label, value in record.get("fields", []):
            compact_value = re.sub(r"\s+", " ", _to_text(value)).strip()
            raw_line = f"{label}: {compact_value}" if compact_value else f"{label}:"
            wrapped = _wrap_text(measure, raw_line, font_body, body_w)
            lines.extend((line, COLOR_TEXT, font_body, body_line_h) for line in wrapped)
        block_h = sum(line_h for _, _, _, line_h in lines) + 12
        layout.append({"lines": lines, "height": block_h})
        total_h += block_h
    total_h += pad_y

    img = Image.new("RGB", (width, total_h), COLOR_BG)
    draw = ImageDraw.Draw(img)

    y = pad_y
    for block in layout:
        block_bottom = y + block["height"] - 2
        draw.rectangle(
            [(pad_x, y - 5), (width - pad_x, block_bottom)],
            fill=COLOR_FIELD_BG,
            outline=COLOR_BORDER,
        )
        text_y = y
        for line, color, font, line_h in block["lines"]:
            draw.text((body_x, text_y), line, fill=color, font=font)
            text_y += line_h
        y += block["height"]

    img.info["recent_trace_labels"] = display_labels
    return img


def stack_recent_trace_on_view(
    recent_trace: Optional[Image.Image],
    view_image: Optional[Image.Image],
    *,
    separator_height: int = 6,
    target_trace_ratio: float = 0.62,
    min_view_height: int = 520,
) -> Optional[Image.Image]:
    """Stack RecentTrace above a view, keeping recent raw history dominant."""
    if recent_trace is None:
        return view_image
    if view_image is None:
        return recent_trace

    width = max(recent_trace.width, view_image.width)

    if recent_trace.width != width:
        recent_trace = recent_trace.resize((width, recent_trace.height), Image.Resampling.LANCZOS)
    if view_image.width != width:
        new_h = max(1, round(view_image.height * width / view_image.width))
        view_image = view_image.resize((width, new_h), Image.Resampling.LANCZOS)

    ratio = max(0.05, min(0.9, float(target_trace_ratio)))
    target_view_h = int(recent_trace.height * (1.0 - ratio) / ratio) - separator_height
    target_view_h = max(min_view_height, target_view_h)
    if view_image.height > target_view_h:
        view_image = view_image.resize((width, target_view_h), Image.Resampling.LANCZOS)

    height = recent_trace.height + separator_height + view_image.height
    out = Image.new("RGB", (width, height), COLOR_BG)
    out.paste(recent_trace, (0, 0))
    draw = ImageDraw.Draw(out)
    y = recent_trace.height
    draw.rectangle([(0, y), (width, y + separator_height)], fill=COLOR_BG)
    draw.line([(0, y + separator_height // 2), (width, y + separator_height // 2)], fill=COLOR_SEPARATOR)
    out.paste(view_image, (0, y + separator_height))
    out.info.update(getattr(view_image, "info", {}))
    out.info["recent_trace_height"] = recent_trace.height
    out.info["stacked_view_height"] = view_image.height
    out.info["recent_trace_target_ratio"] = ratio
    return out
