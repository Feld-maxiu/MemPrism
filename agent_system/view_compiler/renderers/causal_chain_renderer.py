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

"""VLM-friendly dependency chain renderer."""

from __future__ import annotations

from typing import Any, Dict, List

from PIL import Image, ImageDraw

from .base import (
    COLOR_BORDER,
    COLOR_PANEL_BG,
    COLOR_PANEL_BG_ALT,
    COLOR_TEXT,
    COLOR_TEXT_LIGHT,
    BaseRenderer,
    _get_font,
    display_step_label,
    draw_wrapped_text,
    line_height,
    outcome_color,
    outcome_label,
    wrap_text,
    wrapped_text_height,
)
from ..extractors.base import IntermediateStruct


class DependencyChainRenderer(BaseRenderer):
    """Render anchor + linked previous events as vertical large-text cards."""

    view_type = "dependency_chain"
    max_entries = 14

    def render(self, data: IntermediateStruct) -> Image.Image:
        entries = data.entries
        if not entries:
            return self._empty_view(BaseRenderer._empty_message(data, "No linked events to show."))

        width = self.default_width
        pad = self.default_padding
        card_w = width - pad * 2 - 42
        body_w = card_w - 168
        title_font = _get_font(19)
        label_font = _get_font(15)
        body_font = _get_font(18)
        note_font = _get_font(15)
        measure = ImageDraw.Draw(Image.new("RGB", (width, 1), (255, 255, 255)))

        shown_entries = entries[-self.max_entries:]
        omitted = max(0, len(entries) - len(shown_entries))
        highlights = set(data.highlights)
        first_shown_idx = len(entries) - len(shown_entries)

        layouts: List[Dict[str, Any]] = []
        total_h = 22
        if omitted:
            total_h += line_height(measure, note_font, pad=5) + 12

        for display_idx, entry in enumerate(shown_entries):
            original_idx = first_shown_idx + display_idx
            delta_keys = entry.get("delta_keys", [])
            fields = [
                ("Step", display_step_label(entry.get("step", original_idx))),
                ("Role", entry.get("role", "linked_previous")),
                ("Entity", entry.get("entity", "unknown")),
                ("Action", entry.get("action_label") or entry.get("act_type", "-")),
                ("Outcome", outcome_label(entry.get("outcome_type", "-"), entry.get("tags", []))),
                ("Changes", ", ".join(str(x) for x in delta_keys) if delta_keys else "-"),
            ]
            row_layouts = []
            card_h = 18 + line_height(measure, title_font, pad=5)
            for label, value in fields:
                lines = wrap_text(measure, value, body_font, body_w)
                row_h = max(
                    line_height(measure, label_font, pad=5),
                    wrapped_text_height(measure, lines, body_font, pad=5),
                ) + 8
                row_layouts.append((label, lines, row_h))
                card_h += row_h
            card_h += 18
            layouts.append({
                "entry": entry,
                "index": original_idx,
                "rows": row_layouts,
                "height": card_h,
                "highlight": original_idx in highlights,
            })
            total_h += card_h + 18

        total_h += 24
        draw, img = self._make_canvas(width, total_h)
        y = 22

        if omitted:
            draw.text(
                (pad, y),
                f"Showing most recent {len(shown_entries)} of {len(entries)} linked events.",
                fill=COLOR_TEXT_LIGHT,
                font=note_font,
            )
            y += line_height(draw, note_font, pad=5) + 12

        line_x = pad + 18
        if layouts:
            draw.line(
                [(line_x, y + 12), (line_x, y + sum(item["height"] + 18 for item in layouts) - 18)],
                fill=COLOR_BORDER,
                width=3,
            )

        for chain_pos, item in enumerate(layouts):
            entry = item["entry"]
            card_x = pad + 42
            card_bg = COLOR_PANEL_BG_ALT if item["highlight"] else COLOR_PANEL_BG
            draw.ellipse(
                [(line_x - 8, y + 18), (line_x + 8, y + 34)],
                fill=outcome_color(outcome_label(entry.get("outcome_type", ""), entry.get("tags", []))),
            )
            draw.rounded_rectangle(
                [(card_x, y), (card_x + card_w, y + item["height"])],
                radius=8,
                fill=card_bg,
                outline=COLOR_BORDER,
                width=1,
            )
            if entry.get("role") == "anchor":
                title = "Anchor event"
            elif chain_pos == 0:
                title = "Linked previous event"
            else:
                title = "Linked previous event"
            draw.text((card_x + 18, y + 14), title, fill=COLOR_TEXT, font=title_font)
            fy = y + 14 + line_height(draw, title_font, pad=5) + 8
            for label, lines, row_h in item["rows"]:
                draw.text((card_x + 18, fy), f"{label}:", fill=COLOR_TEXT_LIGHT, font=label_font)
                draw_wrapped_text(draw, (card_x + 168, fy), lines, body_font, fill=COLOR_TEXT, line_pad=5)
                fy += row_h
            y += item["height"] + 18

        self._draw_footer(draw, data, width, y)
        return img

    def _empty_view(self, message: str) -> Image.Image:
        draw, img = self._make_canvas(self.default_width, 120)
        font = _get_font(18)
        draw.text((self.default_padding, 42), message, fill=COLOR_TEXT_LIGHT, font=font)
        return img
