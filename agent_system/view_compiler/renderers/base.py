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
Base renderer and shared constants for the optical rendering module R.

Section 2.5: each view type has a corresponding layout template.  All renderers
share PIL font loading (with LRU cache, following agentocr/utils.py pattern),
color constants, and a common render() interface.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from agent_system.view_compiler.extractors.base import IntermediateStruct


# ===========================================================================
# Font loading  (cached, following agentocr/utils.py pattern)
# ===========================================================================

_FONT_CACHE: Dict[str, ImageFont.FreeTypeFont] = {}
_FONT_SEARCH_PATHS: List[str] = [
    # Windows
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/msyh.ttc",       # Microsoft YaHei (Chinese)
    "C:/Windows/Fonts/simsun.ttc",     # SimSun (Chinese)
    "C:/Windows/Fonts/msgothic.ttc",   # MS Gothic (Japanese support)
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    # macOS
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
]


@lru_cache(maxsize=8)
def _get_font(size: int) -> ImageFont.FreeTypeFont:
    """Load a TrueType font of the given size, with caching."""
    for path in _FONT_SEARCH_PATHS:
        try:
            font = ImageFont.truetype(path, size)
            _FONT_CACHE[path] = font
            return font
        except (IOError, OSError):
            continue
    # Fallback to PIL default
    return ImageFont.load_default()


# ===========================================================================
# Color palette
# ===========================================================================

# Outcome-based colors
COLOR_SUCCESS = (76, 175, 80)       # green
COLOR_FAILURE = (244, 67, 54)       # red
COLOR_EXCEPTION = (156, 39, 176)    # purple
COLOR_NO_CHANGE = (158, 158, 158)   # grey
COLOR_STATE_CHANGE = (33, 150, 243) # blue

# View-type accent colors
COLOR_TIMELINE = (63, 81, 181)       # indigo
COLOR_STATE_TABLE = (0, 150, 136)    # teal
COLOR_ACTION_OUTCOME = (255, 152, 0) # amber
COLOR_CAUSAL_CHAIN = (233, 30, 99)   # pink
COLOR_DIFF = (96, 125, 139)          # blue-grey
COLOR_TEMPORAL_TRACE = COLOR_TIMELINE
COLOR_ENTITY_STATE = COLOR_STATE_TABLE
COLOR_ACTION_EFFECT = COLOR_ACTION_OUTCOME
COLOR_DEPENDENCY_CHAIN = COLOR_CAUSAL_CHAIN

# Layout
COLOR_BG = (255, 255, 255)          # white background
COLOR_PANEL_BG = (250, 250, 250)    # very light panel background
COLOR_PANEL_BG_ALT = (247, 249, 252)
COLOR_TEXT = (33, 33, 33)           # dark text
COLOR_TEXT_LIGHT = (92, 98, 112)    # secondary text
COLOR_BORDER = (220, 224, 230)      # light border
COLOR_HIGHLIGHT_BG = (255, 250, 232) # light amber highlight
COLOR_HEADER_BG = (245, 245, 245)    # header background
COLOR_ARROW = (33, 33, 33)          # arrow/causal link color


def outcome_color(outcome_str: str) -> Tuple[int, int, int]:
    """Return color for an outcome_type string."""
    s = outcome_str.lower() if outcome_str else ""
    if "exception" in s:
        return COLOR_EXCEPTION
    if "unproductive_repeat" in s or "no_observed_change" in s or "no_change" in s or "nochange" in s:
        return COLOR_NO_CHANGE
    if "state_update" in s or "state_change" in s:
        return COLOR_STATE_CHANGE
    if "success" in s:
        return COLOR_SUCCESS
    return COLOR_SUCCESS


def outcome_label(outcome_str: Any, tags: Any = None) -> str:
    """Return the VLM-facing outcome label from structured outcome_type."""
    raw = "" if outcome_str is None else str(outcome_str)
    parts = [
        part.strip()
        for part in re.split(r"[|,/\s]+", raw.lower().replace("outcometype.", ""))
        if part.strip()
    ]
    if "exception" in parts:
        return "exception"
    if "state_update" in parts or "state_change" in parts:
        return "state_update"
    if "no_observed_change" in parts or "no_change" in parts or "nochange" in parts:
        return "no_observed_change"
    return raw or "unknown"


def display_step_label(step: Any) -> str:
    """Render internal 0-based step indices as human-facing 1-based labels."""
    try:
        numeric = float(step)
        if numeric.is_integer():
            return str(int(numeric) + 1)
    except (TypeError, ValueError):
        pass
    text = "" if step is None else str(step).strip()
    return text or "-"


def truncate_middle(text: Any, max_chars: int) -> str:
    """Trim long text while preserving both prefix and suffix signal."""
    value = "" if text is None else str(text)
    if max_chars <= 0:
        return ""
    if len(value) <= max_chars:
        return value
    if max_chars <= 3:
        return value[:max_chars]

    keep = max_chars - 3
    head = (keep + 1) // 2
    tail = keep - head
    if tail <= 0:
        return value[:head] + "..."
    return value[:head] + "..." + value[-tail:]


def stringify(text: Any) -> str:
    """Convert optional renderer values into stable display text."""
    if text is None:
        return ""
    return str(text)


def text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0]


def line_height(draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont, pad: int = 5) -> int:
    bbox = draw.textbbox((0, 0), "Ag", font=font)
    return (bbox[3] - bbox[1]) + pad


def _break_long_word(
    draw: ImageDraw.ImageDraw,
    word: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    if max_width <= 4:
        return [word]
    chunks: List[str] = []
    current = ""
    for char in word:
        trial = current + char
        if current and text_width(draw, trial, font) > max_width:
            chunks.append(current)
            current = char
        else:
            current = trial
    if current:
        chunks.append(current)
    return chunks or [word]


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: Any,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    """Wrap text for VLM-readable cards without dropping characters."""
    value = stringify(text).replace("\r\n", "\n").replace("\r", "\n")
    if not value:
        return ["-"]

    lines: List[str] = []
    for paragraph in value.split("\n"):
        if not paragraph:
            lines.append("")
            continue

        current = ""
        for word in paragraph.expandtabs(2).split(" "):
            pieces = [word]
            if text_width(draw, word, font) > max_width:
                pieces = _break_long_word(draw, word, font, max_width)
            for piece in pieces:
                trial = piece if not current else current + " " + piece
                if current and text_width(draw, trial, font) > max_width:
                    lines.append(current)
                    current = piece
                else:
                    current = trial
        if current:
            lines.append(current)

    return lines or ["-"]


def wrapped_text_height(
    draw: ImageDraw.ImageDraw,
    lines: List[str],
    font: ImageFont.ImageFont,
    pad: int = 5,
) -> int:
    return max(1, len(lines)) * line_height(draw, font, pad=pad)


def draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    lines: List[str],
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int] = COLOR_TEXT,
    line_pad: int = 5,
) -> int:
    """Draw wrapped lines and return the y position after the text."""
    x, y = xy
    step = line_height(draw, font, pad=line_pad)
    for line in lines:
        draw.text((x, y), line, fill=fill, font=font)
        y += step
    return y


# ===========================================================================
# BaseRenderer
# ===========================================================================

class BaseRenderer(ABC):
    """Abstract base for optical view renderers.

    Each subclass renders an IntermediateStruct into a PIL.Image following
    the layout template for its view type (Section 2.5).
    """

    view_type: str = ""
    accent_color: Tuple[int, int, int] = COLOR_BORDER
    default_width: int = 1280
    default_padding: int = 28
    line_height: int = 28
    header_height: int = 0

    @staticmethod
    def _empty_message(data: IntermediateStruct, default_msg: str) -> str:
        """Build filter-aware empty view message."""
        outcome_filter = str(data.summary.get("outcome_filter", "all"))
        time_window = str(data.summary.get("time_window", "all"))
        _STEPS = {"k1": "6", "k2": "10"}
        steps = _STEPS.get(time_window)
        window_text = f"recent {steps} steps" if steps else "all steps"
        if outcome_filter == "all":
            return f"{default_msg} ({window_text})"
        return f"No {outcome_filter} events in {window_text}."

    @abstractmethod
    def render(self, data: IntermediateStruct) -> Image.Image:
        """Render the intermediate struct into an optical view image.

        Parameters
        ----------
        data : IntermediateStruct
            Structured representation from an extractor.

        Returns
        -------
        PIL.Image
            The rendered optical view V_t.
        """
        ...

    def _make_canvas(self, width: int, height: int) -> Tuple[ImageDraw.Draw, Image.Image]:
        """Create a white canvas and return (draw, image)."""
        img = Image.new("RGB", (width, height), COLOR_BG)
        draw = ImageDraw.Draw(img)
        return draw, img

    def _draw_header(
        self,
        draw: ImageDraw.Draw,
        title: str,
        labels: List[str],
        width: int,
        y: int = 0,
    ) -> int:
        """Return a clean content origin without drawing a view-type banner."""
        return y + 18

    def _draw_footer(
        self, draw: ImageDraw.Draw, data: IntermediateStruct, width: int, y: int
    ) -> None:
        """Draw a subtle summary footer line."""
        font = _get_font(15)
        summary_parts = [
            f"{k}={v}"
            for k, v in data.summary.items()
            if not str(k).startswith("_") and not isinstance(v, (list, dict, tuple, set))
        ]
        text = " | ".join(summary_parts) if summary_parts else ""
        if text:
            draw.text(
                (self.default_padding, y + 4),
                text,
                fill=COLOR_TEXT_LIGHT,
                font=font,
            )

    def _draw_badge(
        self,
        draw: ImageDraw.Draw,
        x: int,
        y: int,
        text: str,
        bg_color: Tuple[int, int, int],
        text_color: Tuple[int, int, int] = (255, 255, 255),
    ) -> int:
        """Draw a small colored badge and return width used."""
        font = _get_font(15)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = 4
        draw.rounded_rectangle(
            [(x, y + 2), (x + tw + pad * 2, y + th + 8)],
            radius=4,
            fill=bg_color,
        )
        draw.text((x + pad, y + 4), text, fill=text_color, font=font)
        return tw + pad * 2 + 6

    def _recent_event_strip_layout(
        self,
        data: IntermediateStruct,
        width: int,
    ) -> Optional[Tuple[List[Tuple[List[str], str, int]], int]]:
        """Prepare compact recent event rows for delta-focused views."""
        events = data.summary.get("_recent_events") if data.summary else None
        if not events:
            return None

        pad = 20
        row_gap = 4
        body_w = width - pad * 2 - 20
        body_font = _get_font(15)
        measure = ImageDraw.Draw(Image.new("RGB", (width, 1), COLOR_BG))

        layouts: List[Tuple[List[str], str, int]] = []
        total_h = 10
        for event in events:
            outcome = outcome_label(event.get("outcome_type", ""), event.get("tags", []))
            action = event.get("action") or event.get("act_type") or "-"
            row = (
                f"Step {display_step_label(event.get('step', '-'))} | action: {action} | "
                f"entity: {event.get('entity', 'unknown')} | outcome: {outcome} | "
                f"changes: {event.get('changes') or '-'}"
            )
            lines = wrap_text(measure, row, body_font, body_w)
            row_h = 10 + wrapped_text_height(measure, lines, body_font, pad=3)
            layouts.append((lines, outcome, row_h))
            total_h += row_h + row_gap
        total_h += 8
        return layouts, total_h

    def _recent_event_strip_height(self, data: IntermediateStruct, width: int) -> int:
        layout = self._recent_event_strip_layout(data, width)
        return layout[1] if layout is not None else 0

    def _draw_recent_event_strip_into(
        self,
        draw: ImageDraw.ImageDraw,
        data: IntermediateStruct,
        width: int,
        y: int,
    ) -> int:
        """Draw compact recent event rows on an existing canvas."""
        layout = self._recent_event_strip_layout(data, width)
        if layout is None:
            return y

        layouts, total_h = layout
        pad = 20
        row_gap = 4
        body_font = _get_font(15)
        current_y = y + 8

        for lines, outcome, row_h in layouts:
            draw.rounded_rectangle(
                [(pad, current_y), (width - pad, current_y + row_h)],
                radius=5,
                fill=COLOR_PANEL_BG,
                outline=COLOR_BORDER,
                width=1,
            )
            draw.rounded_rectangle(
                [(pad, current_y), (pad + 7, current_y + row_h)],
                radius=4,
                fill=outcome_color(outcome),
            )
            draw_wrapped_text(draw, (pad + 16, current_y + 5), lines, body_font, fill=COLOR_TEXT, line_pad=3)
            current_y += row_h + row_gap
        return y + total_h

    def _recent_event_strip(self, data: IntermediateStruct, width: int) -> Optional[Image.Image]:
        """Render compact recent event rows for delta-focused views."""
        layout = self._recent_event_strip_layout(data, width)
        if layout is None:
            return None

        _, total_h = layout
        draw, img = self._make_canvas(width, total_h)
        self._draw_recent_event_strip_into(draw, data, width, 0)
        events = data.summary.get("_recent_events") if data.summary else []
        img.info["recent_event_strip_count"] = len(events)
        return img

    def _stack_recent_event_strip(self, image: Image.Image, data: IntermediateStruct) -> Image.Image:
        """Stack compact recent event rows above an existing rendered view."""
        width = max(self.default_width, image.width)
        strip = self._recent_event_strip(data, width)
        if strip is None:
            return image

        out = Image.new("RGB", (width, strip.height + image.height), COLOR_BG)
        out.paste(strip, (0, 0))
        out.paste(image, ((width - image.width) // 2, strip.height))
        out.info.update(getattr(image, "info", {}))
        out.info["recent_event_strip_count"] = len(data.summary.get("_recent_events", []))
        return out
