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
Layout primitives for optical view rendering.

Section 2.5: "a finite set of structural primitives — tables, columns, arrows,
lists, and highlight zones — assembled directly into images."

These utilities are shared across all five view-type renderers.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


def resize_to_fit(img: Image.Image, max_width: int, max_height: int) -> Image.Image:
    """Scale an image proportionally into a bounding box."""
    ratio = min(max_width / img.width, max_height / img.height)
    size = (max(1, int(img.width * ratio)), max(1, int(img.height * ratio)))
    return img.resize(size, Image.LANCZOS)

from .base import (
    COLOR_BORDER,
    COLOR_HIGHLIGHT_BG,
    COLOR_HEADER_BG,
    COLOR_TEXT,
    COLOR_TEXT_LIGHT,
    _get_font,
    truncate_middle,
)


@lru_cache(maxsize=8)
def multimodal_font(size: int) -> ImageFont.FreeTypeFont:
    """Load a scalable font without changing the legacy text renderer font."""
    for path in (
        "/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except (IOError, OSError):
            continue
    return _get_font(size)


def draw_table(
    draw: ImageDraw.Draw,
    x: int,
    y: int,
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[int],
    row_height: int = 24,
    highlight_rows: Optional[List[int]] = None,
    header_bg: Tuple[int, int, int] = COLOR_HEADER_BG,
    border_color: Tuple[int, int, int] = COLOR_BORDER,
) -> int:
    """Draw a simple table with headers and rows.

    Returns the y position after the table.
    """
    highlight_rows = highlight_rows or []
    font_header = _get_font(11)
    font_cell = _get_font(10)

    # Header row
    cx = x
    for hdr, cw in zip(headers, col_widths):
        draw.rectangle(
            [(cx, y), (cx + cw, y + row_height)],
            fill=header_bg,
            outline=border_color,
        )
        draw.text((cx + 4, y + 3), str(hdr), fill=COLOR_TEXT, font=font_header)
        cx += cw

    y += row_height

    # Data rows
    for row_idx, row in enumerate(rows):
        is_highlight = row_idx in highlight_rows
        bg = COLOR_HIGHLIGHT_BG if is_highlight else None
        cx = x
        for cell, cw in zip(row, col_widths):
            if bg:
                draw.rectangle(
                    [(cx, y), (cx + cw, y + row_height)],
                    fill=bg,
                    outline=border_color,
                )
            else:
                draw.rectangle(
                    [(cx, y), (cx + cw, y + row_height)],
                    outline=border_color,
                )
            cell_text = str(cell)[:cw // 7]  # truncate to fit
            draw.text((cx + 4, y + 3), cell_text, fill=COLOR_TEXT, font=font_cell)
            cx += cw
        y += row_height

    return y


def draw_two_column_cards(
    draw: ImageDraw.Draw,
    x: int,
    y: int,
    left_header: str,
    right_header: str,
    pairs: List[Tuple[str, str]],
    left_colors: List[Tuple[int, int, int]],
    right_colors: List[Tuple[int, int, int]],
    card_width: int = 760,
    col_ratio: float = 0.45,
    card_gap: int = 4,
) -> int:
    """Draw left-right column cards (action → outcome alignment).

    Each card has a left panel (action) and right panel (outcome) separated
    by an arrow indicator.  Returns y after all cards.
    """
    font_header = _get_font(11)
    font_card = _get_font(10)
    card_h = 28
    left_w = int(card_width * col_ratio)
    arrow_w = 30
    right_w = card_width - left_w - arrow_w

    # Column headers
    draw.text((x + 8, y + 4), left_header, fill=COLOR_TEXT_LIGHT, font=font_header)
    cx_right = x + left_w + arrow_w + 8
    draw.text((cx_right, y + 4), right_header, fill=COLOR_TEXT_LIGHT, font=font_header)
    y += 20

    for i, (left_text, right_text) in enumerate(pairs):
        lc = left_colors[i] if i < len(left_colors) else COLOR_BORDER
        rc = right_colors[i] if i < len(right_colors) else COLOR_BORDER

        # Left panel
        draw.rectangle(
            [(x, y), (x + left_w, y + card_h)],
            outline=lc,
            width=2,
        )
        draw.text(
            (x + 6, y + 5),
            truncate_middle(left_text, left_w // 7),
            fill=COLOR_TEXT,
            font=font_card,
        )

        # Arrow
        arrow_x = x + left_w + 6
        draw.text(
            (arrow_x, y + 4),
            "→",
            fill=lc,
            font=_get_font(12),
        )

        # Right panel
        rx = x + left_w + arrow_w
        draw.rectangle(
            [(rx, y), (rx + right_w, y + card_h)],
            outline=rc,
            width=2,
        )
        draw.text(
            (rx + 6, y + 5),
            truncate_middle(right_text, right_w // 7),
            fill=COLOR_TEXT,
            font=font_card,
        )

        y += card_h + card_gap

    return y


def draw_arrow_chain(
    draw: ImageDraw.Draw,
    x: int,
    y: int,
    nodes: List[str],
    node_details: List[str],
    direction: str = "left-to-right",
    node_width: int = 160,
    node_height: int = 72,
    arrow_size: int = 44,
) -> int:
    """Draw a chain of nodes connected by arrows (causal chain).

    Nodes are drawn from left (earlier source) to right (current origin).
    Returns y position after the chain.
    """
    font_node_title = _get_font(10)
    font_node_detail = _get_font(8)
    total_w = len(nodes) * node_width + max(0, len(nodes) - 1) * arrow_size
    start_x = x

    for i, (node, detail) in enumerate(zip(nodes, node_details)):
        nx = start_x + i * (node_width + arrow_size)

        # Node background
        draw.rounded_rectangle(
            [(nx, y), (nx + node_width, y + node_height)],
            radius=6,
            outline=COLOR_BORDER,
            width=2,
        )

        # Node title (centered) — split on newline if present
        lines = node.split("\n")
        title_y = y + 8
        for line in lines:
            title_bbox = draw.textbbox((0, 0), line, font=font_node_title)
            tw = title_bbox[2] - title_bbox[0]
            th = title_bbox[3] - title_bbox[1]
            draw.text(
                (nx + max(0, (node_width - tw) // 2), title_y),
                line,
                fill=COLOR_TEXT,
                font=font_node_title,
            )
            title_y += th + 2

        # Detail line — position below title block with safe margin
        detail_bbox = draw.textbbox((0, 0), detail, font=font_node_detail)
        dw = detail_bbox[2] - detail_bbox[0]
        detail_h = detail_bbox[3] - detail_bbox[1]
        detail_y = min(y + node_height - detail_h - 6, title_y + 6)
        draw.text(
            (nx + max(0, (node_width - dw) // 2), detail_y),
            detail,
            fill=COLOR_TEXT_LIGHT,
            font=font_node_detail,
        )

        # Arrow between nodes
        if i < len(nodes) - 1:
            arrow_x = nx + node_width + 2
            mid_y = y + node_height // 2
            draw.line(
                [(arrow_x, mid_y), (arrow_x + arrow_size - 4, mid_y)],
                fill=COLOR_TEXT,
                width=2,
            )
            # Arrowhead
            tip = arrow_x + arrow_size - 2
            draw.polygon(
                [(tip, mid_y), (tip - 6, mid_y - 4), (tip - 6, mid_y + 4)],
                fill=COLOR_TEXT,
            )

    return y + node_height + 8


def draw_diff_rows(
    draw: ImageDraw.Draw,
    x: int,
    y: int,
    rows: List[Tuple[str, str, str]],
    row_height: int = 24,
    col_widths: Tuple[int, int, int] = (120, 300, 300),
    highlight_new: bool = True,
) -> int:
    """Draw before/after diff rows with embedded highlighting.

    Each row: (key, old_value, new_value).
    Returns y after all rows.
    """
    font = _get_font(10)
    font_header = _get_font(11)
    headers = ["Key", "Before", "After"]
    c1, c2, c3 = col_widths

    # Headers
    draw.text((x + 8, y + 3), headers[0], fill=COLOR_TEXT_LIGHT, font=font_header)
    draw.text((x + c1 + 8, y + 3), headers[1], fill=COLOR_TEXT_LIGHT, font=font_header)
    draw.text((x + c1 + c2 + 8, y + 3), headers[2], fill=COLOR_TEXT_LIGHT, font=font_header)
    y += 20

    for key, old_val, new_val in rows:
        row_y = y

        # Highlight changed rows
        if old_val != new_val:
            draw.rectangle(
                [(x, row_y), (x + sum(col_widths), row_y + row_height)],
                fill=(255, 248, 225),  # light yellow
            )

        draw.text((x + 8, row_y + 3), str(key), fill=COLOR_TEXT, font=font)
        draw.text((x + c1 + 8, row_y + 3), str(old_val or "-"), fill=COLOR_TEXT_LIGHT, font=font)
        draw.text(
            (x + c1 + c2 + 8, row_y + 3),
            str(new_val or "-"),
            fill=COLOR_TEXT if new_val != old_val else COLOR_TEXT_LIGHT,
            font=font,
        )
        y += row_height

    return y
