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

"""VLM-friendly timeline renderer."""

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
from .layout_primitives import (
    multimodal_font,
    resize_to_fit,
)
from ..extractors.base import IntermediateStruct


class TemporalTraceRenderer(BaseRenderer):
    """Render a temporal sequence as compact, readable evidence rows."""

    view_type = "temporal_trace"
    max_entries = 12

    def render(self, data: IntermediateStruct) -> Image.Image:
        entries = data.entries
        if not entries:
            return self._empty_view(BaseRenderer._empty_message(data, "No events to show."))

        multimodal = bool(data.obs_images_by_step) or any(
            image is not None for image in data.obs_images
        )
        width = 760 if multimodal else self.default_width
        pad = 16 if multimodal else 20
        card_w = width - pad * 2
        body_font = multimodal_font(22) if multimodal else _get_font(16)
        note_font = multimodal_font(17) if multimodal else _get_font(14)
        measure = ImageDraw.Draw(Image.new("RGB", (width, 1), (255, 255, 255)))

        shown_entries = entries[-self.max_entries:]
        omitted = max(0, len(entries) - len(shown_entries))
        first_shown_idx = len(entries) - len(shown_entries)
        highlights = set(data.highlights)

        layouts: List[Dict[str, Any]] = []
        total_h = 14
        if omitted:
            total_h += line_height(measure, note_font, pad=3) + 8

        for display_idx, entry in enumerate(shown_entries):
            original_idx = first_shown_idx + display_idx
            step = int(entry.get("image_step", original_idx))
            obs = data.obs_images_by_step.get(step)
            if obs is None and original_idx < len(data.obs_images):
                obs = data.obs_images[original_idx]
            thumbnail = (
                resize_to_fit(obs, 120, 80)
                if multimodal and obs is not None
                else None
            )

            delta_keys = entry.get("delta_keys", [])
            changes = ", ".join(str(x) for x in delta_keys) if delta_keys else "-"
            shown_outcome = outcome_label(entry.get("outcome_type", "-"), entry.get("tags", []))
            summary = (
                f"Step {display_step_label(entry.get('step', original_idx))} | "
                f"action: {entry.get('action_label') or entry.get('act_type', '-')} | "
                f"outcome: {shown_outcome} | "
                f"changes: {changes}"
            )

            image_reserve = thumbnail.width + 16 if thumbnail else 0
            body_w = card_w - 28 - image_reserve
            lines = wrap_text(measure, summary, body_font, body_w)
            line_limit = 3 if multimodal else 2
            if len(lines) > line_limit:
                lines = lines[:line_limit]
                lines[-1] = lines[-1].rstrip()
                if not lines[-1].endswith("..."):
                    lines[-1] += " ..."
            text_h = wrapped_text_height(measure, lines, body_font, pad=3)
            card_h = 12 + text_h
            if thumbnail is not None:
                card_h = max(card_h, thumbnail.height + 12)

            layouts.append({
                "entry": entry,
                "index": original_idx,
                "lines": lines,
                "height": card_h,
                "highlight": original_idx in highlights,
                "obs_img": thumbnail,
                "text_height": text_h,
            })
            total_h += card_h + 6

        total_h += 8 if multimodal else 10
        draw, img = self._make_canvas(width, total_h)
        y = 14

        if omitted:
            draw.text(
                (pad, y),
                f"Showing most recent {len(shown_entries)} of {len(entries)} events.",
                fill=COLOR_TEXT_LIGHT,
                font=note_font,
            )
            y += line_height(draw, note_font, pad=3) + 8

        for item in layouts:
            entry = item["entry"]
            card_bg = COLOR_PANEL_BG_ALT if item["highlight"] else COLOR_PANEL_BG
            draw.rounded_rectangle(
                [(pad, y), (pad + card_w, y + item["height"])],
                radius=6,
                fill=card_bg,
                outline=COLOR_BORDER,
                width=1,
            )
            outcome = outcome_label(entry.get("outcome_type", ""), entry.get("tags", []))
            draw.rounded_rectangle(
                [(pad, y), (pad + 8, y + item["height"])],
                radius=4,
                fill=outcome_color(outcome),
            )

            text_y = (
                y + (item["height"] - item["text_height"]) // 2
                if multimodal
                else y + 6
            )
            draw_wrapped_text(
                draw,
                (pad + 18, text_y),
                item["lines"],
                body_font,
                fill=COLOR_TEXT,
                line_pad=3,
            )

            obs_img = item["obs_img"]
            if obs_img is not None:
                ox = pad + card_w - obs_img.width - 8
                oy = y + (item["height"] - obs_img.height) // 2
                img.paste(obs_img, (ox, oy))

            y += item["height"] + 6

        if not multimodal:
            self._draw_footer(draw, data, width, y)
        return img

    def _empty_view(self, message: str) -> Image.Image:
        draw, img = self._make_canvas(self.default_width, 120)
        font = _get_font(18)
        draw.text((self.default_padding, 42), message, fill=COLOR_TEXT_LIGHT, font=font)
        return img
