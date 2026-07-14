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
from .layout_primitives import resize_to_fit
from ..extractors.base import IntermediateStruct


class DependencyChainRenderer(BaseRenderer):
    """Render compact history rows with an expanded anchor event."""

    view_type = "dependency_chain"
    max_entries = 14
    max_render_width = 840
    history_line_limit = 2

    def _truncate_lines(
        self,
        lines: List[str],
        max_lines: int,
    ) -> List[str]:
        if len(lines) <= max_lines:
            return lines

        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip()
        if not lines[-1].endswith("..."):
            lines[-1] += " ..."
        return lines

    @staticmethod
    def _format_changes(delta_keys: List[Any], limit: int = 2) -> str:
        if not delta_keys:
            return "-"
        shown = []
        for key in delta_keys[:limit]:
            text = str(key)
            if "=" in text:
                lhs, rhs = text.split("=", 1)
                text = f"{lhs}->{rhs}"
            shown.append(text)
        if len(delta_keys) > limit:
            shown.append("...")
        return ", ".join(shown)

    def _history_summary(self, entry: Dict[str, Any]) -> str:
        step = display_step_label(entry.get("step", "-"))
        action = entry.get("action_label") or entry.get("act_type", "-")
        outcome = outcome_label(entry.get("outcome_type", "-"), entry.get("tags", []))
        changes = self._format_changes(entry.get("delta_keys", []))
        return (
            f"Step {step} | "
            f"action: {action} | "
            f"outcome: {outcome} | "
            f"changes: {changes}"
        )

    def _history_summary_lines(
        self,
        entry: Dict[str, Any],
        measure: ImageDraw.ImageDraw,
        font,
        max_width: int,
    ) -> List[str]:
        lines = wrap_text(measure, self._history_summary(entry), font, max_width)
        return self._truncate_lines(lines, self.history_line_limit)

    def _anchor_lines(
        self,
        entry: Dict[str, Any],
        measure: ImageDraw.ImageDraw,
        font,
        max_width: int,
    ) -> List[List[str]]:
        action = entry.get("action_label") or entry.get("act_type", "-")
        step = display_step_label(entry.get("step", "-"))
        outcome = outcome_label(entry.get("outcome_type", "-"), entry.get("tags", []))
        changes = self._format_changes(entry.get("delta_keys", []), limit=3)
        raw_lines = [
            self._truncate_lines(wrap_text(measure, action, font, max_width), 2),
            self._truncate_lines(
                wrap_text(measure, f"Step {step} | outcome {outcome}", font, max_width),
                2,
            ),
            self._truncate_lines(wrap_text(measure, f"Changes: {changes}", font, max_width), 2),
        ]
        return [lines for lines in raw_lines if lines]

    def _draw_chain_footer(
        self,
        draw: ImageDraw.ImageDraw,
        data: IntermediateStruct,
        width: int,
        y: int,
    ) -> None:
        chain_length = data.summary.get("chain_length", len(data.entries))
        draw.text(
            (self.default_padding, y + 4),
            f"chain_length={chain_length}",
            fill=COLOR_TEXT_LIGHT,
            font=_get_font(14),
        )

    def render(self, data: IntermediateStruct) -> Image.Image:
        entries = data.entries
        if not entries:
            return self._empty_view(BaseRenderer._empty_message(data, "No linked events to show."))

        multimodal = bool(data.obs_images_by_step) or any(
            image is not None for image in data.obs_images
        )
        width = min(self.default_width, self.max_render_width)
        pad = 24
        line_x = pad + 10
        content_x = pad + 28
        content_w = width - content_x - pad
        body_w = content_w - 28
        anchor_body_w = content_w - 24
        title_font = _get_font(18)
        body_font = _get_font(16)
        note_font = _get_font(14)
        measure = ImageDraw.Draw(Image.new("RGB", (width, 1), (255, 255, 255)))

        shown_entries = entries[-self.max_entries:]
        omitted = max(0, len(entries) - len(shown_entries))
        highlights = set(data.highlights)
        history_entries = [e for e in shown_entries if e.get("role") != "anchor"]
        anchor_entries = [e for e in shown_entries if e.get("role") == "anchor"]

        layouts: List[Dict[str, Any]] = []
        total_h = 22
        if omitted:
            total_h += line_height(measure, note_font, pad=5) + 12

        for entry in history_entries:
            obs = data.obs_images_by_step.get(int(entry.get("step", -1)))
            thumbnail = resize_to_fit(obs, 96, 56) if obs is not None else None
            text_w = body_w - (thumbnail.width + 8 if thumbnail else 0)
            summary_lines = self._history_summary_lines(
                entry, measure, body_font, text_w)
            row_h = 12 + wrapped_text_height(measure, summary_lines, body_font, pad=3)
            if thumbnail is not None:
                row_h = max(row_h, thumbnail.height + 8)
            layouts.append({
                "entry": entry, "kind": "history",
                "summary_lines": summary_lines,
                "summary_text": self._history_summary(entry),
                "height": row_h,
                "highlight": entry in shown_entries and entries.index(entry) in highlights,
                "obs_img": thumbnail,
            })
            total_h += row_h + 6

        for entry in anchor_entries:
            obs = data.obs_images_by_step.get(int(entry.get("step", -1)))
            thumbnail = resize_to_fit(obs, 120, 88) if obs is not None else None
            text_w = anchor_body_w - (thumbnail.width + 8 if thumbnail else 0)
            anchor_lines = self._anchor_lines(entry, measure, body_font, text_w)
            anchor_h = 18 + line_height(measure, title_font, pad=4)
            for lines in anchor_lines:
                anchor_h += wrapped_text_height(measure, lines, body_font, pad=4) + 4
            anchor_h += 14
            if thumbnail is not None:
                anchor_h = max(anchor_h, thumbnail.height + 16)
            layouts.append({
                "entry": entry, "kind": "anchor",
                "title": "Anchor event", "lines": anchor_lines,
                "height": anchor_h, "highlight": True,
                "obs_img": thumbnail,
            })
            total_h += anchor_h + 12

        total_h += 8 if multimodal else 24
        draw, img = self._make_canvas(width, total_h)
        y = 22

        if omitted:
            draw.text(
                (pad, y),
                f"Showing most recent {len(shown_entries)} of {len(entries)} linked events.",
                fill=COLOR_TEXT_LIGHT, font=note_font,
            )
            y += line_height(draw, note_font, pad=5) + 12

        if layouts:
            total_card_h = sum(
                it["height"] + (12 if it["kind"] == "anchor" else 6)
                for it in layouts
            )
            draw.line(
                [(line_x, y + 10), (line_x, y + total_card_h - 12)],
                fill=COLOR_BORDER, width=3,
            )

        for item in layouts:
            entry = item["entry"]
            card_bg = COLOR_PANEL_BG_ALT if item["highlight"] else COLOR_PANEL_BG
            dot_y = y + (item["height"] // 2)
            draw.ellipse(
                [(line_x - 7, dot_y - 7), (line_x + 7, dot_y + 7)],
                fill=outcome_color(outcome_label(entry.get("outcome_type", ""), entry.get("tags", []))),
            )

            if item["kind"] == "history":
                draw.rounded_rectangle(
                    [(content_x, y), (content_x + content_w, y + item["height"])],
                    radius=6, fill=card_bg, outline=COLOR_BORDER, width=1,
                )
                outcome = outcome_label(entry.get("outcome_type", ""), entry.get("tags", []))
                draw.rounded_rectangle(
                    [(content_x, y), (content_x + 8, y + item["height"])],
                    radius=4, fill=outcome_color(outcome),
                )
                draw_wrapped_text(
                    draw, (content_x + 18, y + 6),
                    item["summary_lines"], body_font, fill=COLOR_TEXT, line_pad=3,
                )
                if item["obs_img"] is not None:
                    ox = content_x + content_w - item["obs_img"].width - 4
                    oy = y + (item["height"] - item["obs_img"].height) // 2
                    img.paste(item["obs_img"], (ox, oy))
                y += item["height"] + 6
            else:
                draw.rounded_rectangle(
                    [(content_x, y), (content_x + content_w, y + item["height"])],
                    radius=8, fill=card_bg, outline=COLOR_BORDER, width=1,
                )
                draw.text((content_x + 14, y + 12), item["title"], fill=COLOR_TEXT, font=title_font)
                if item["obs_img"] is not None:
                    ox = content_x + content_w - item["obs_img"].width - 4
                    oy = y + (item["height"] - item["obs_img"].height) // 2
                    img.paste(item["obs_img"], (ox, oy))
                fy = y + 12 + line_height(draw, title_font, pad=4) + 4
                for lines in item["lines"]:
                    draw_wrapped_text(draw, (content_x + 14, fy), lines, body_font, fill=COLOR_TEXT, line_pad=4)
                    fy += wrapped_text_height(draw, lines, body_font, pad=4) + 4
                y += item["height"] + 12

        if not multimodal:
            self._draw_chain_footer(draw, data, width, y)
        img.info["dependency_chain_layout"] = "hybrid_compact"
        img.info["dependency_chain_history_count"] = len(history_entries)
        img.info["dependency_chain_anchor_count"] = len(anchor_entries)
        img.info["dependency_chain_history_line_limit"] = self.history_line_limit
        img.info["dependency_chain_max_width"] = width
        img.info["dependency_chain_footer_keys"] = (
            [] if multimodal else ["chain_length"]
        )
        img.info["dependency_chain_history_row_style"] = "temporal_trace_summary"
        img.info["dependency_chain_history_summary_example"] = (
            layouts[0]["summary_text"] if history_entries else ""
        )
        return img

    def _empty_view(self, message: str) -> Image.Image:
        draw, img = self._make_canvas(self.max_render_width, 120)
        font = _get_font(18)
        draw.text((self.default_padding, 42), message, fill=COLOR_TEXT_LIGHT, font=font)
        return img
