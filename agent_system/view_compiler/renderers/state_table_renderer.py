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
EntityState renderer.

Color-coded state-change matrix: rows = objects, columns = (attribute, time),
cell color encodes change magnitude/type.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

from PIL import Image, ImageDraw

from .base import (
    COLOR_STATE_TABLE,
    COLOR_SUCCESS,
    COLOR_TEXT,
    COLOR_TEXT_LIGHT,
    BaseRenderer,
    _get_font,
    display_step_label,
)
from .layout_primitives import (
    multimodal_font,
    resize_to_fit,
)
from ..extractors.base import IntermediateStruct


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0]


def _line_height(draw: ImageDraw.ImageDraw, font) -> int:
    bbox = draw.textbbox((0, 0), "Ag", font=font)
    return (bbox[3] - bbox[1]) + 2


def _break_long_word(
    draw: ImageDraw.ImageDraw,
    word: str,
    font,
    max_width: int,
) -> List[str]:
    if max_width <= 4:
        return [word]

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


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: Any,
    font,
    max_width: int,
) -> List[str]:
    value = "" if text is None else str(text)
    if not value:
        return ["-"]

    paragraphs = value.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines: List[str] = []

    for paragraph in paragraphs:
        if not paragraph:
            lines.append("")
            continue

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

    return lines or ["-"]


def _distribute_extra_widths(widths: List[int], extra: int) -> List[int]:
    if extra <= 0 or not widths:
        return list(widths)

    out = list(widths)
    for i in range(extra):
        out[i % len(out)] += 1
    return out


class EntityStateRenderer(BaseRenderer):
    """Render entity.attribute value chains as compact state rows."""

    view_type = "entity_state"
    accent_color = COLOR_STATE_TABLE
    max_render_width = 1280
    max_rows = 24

    def render(self, data: IntermediateStruct) -> Image.Image:
        entries = data.entries
        if not entries:
            return self._empty_view(BaseRenderer._empty_message(data, "No state changes to show."))

        multimodal = bool(data.entity_images)
        grouped: Dict[Any, Dict[str, Any]] = defaultdict(
            lambda: {
                "pairs": [],
                "latest_step": 0,
                "latest_entity": "",
                "key": "",
            }
        )
        max_step = 0

        sorted_entries = sorted(
            entries,
            key=lambda entry: (str(entry.get("key", "?")), entry.get("step", 0)),
        )

        for entry in sorted_entries:
            key = str(entry.get("key", "?") or "?")
            entity = str(entry.get("entity", "") or "").strip()
            group_key: Any = (
                (" ".join(entity.lower().split()), key)
                if multimodal
                else key
            )
            step = int(entry.get("step", 0) or 0)
            new_value = entry.get("new_value")
            bucket = grouped[group_key]
            bucket["key"] = key
            if new_value not in (None, ""):
                bucket["pairs"].append((step, str(new_value)))
            if step >= bucket["latest_step"] and entity:
                bucket["latest_entity"] = entity
            bucket["latest_step"] = max(bucket["latest_step"], step)
            max_step = max(max_step, step)

        row_entries: List[Dict[str, Any]] = []
        for group_key, bucket in sorted(grouped.items()):
            key = bucket["key"] if multimodal else group_key
            pairs = bucket["pairs"]
            if pairs:
                value_parts = [
                    f"{val} (step{display_step_label(step)})"
                    for step, val in pairs
                ]
                value_text = " -> ".join(value_parts)
            else:
                value_text = "-"
            row_entries.append(
                {
                    "key": key,
                    "label": key,
                    "value_text": value_text,
                    "latest_step": bucket["latest_step"],
                    "change_count": len(pairs),
                    "entity": bucket["latest_entity"],
                }
            )

        row_entries.sort(key=lambda item: item["label"])
        if len(row_entries) > self.max_rows:
            row_entries = row_entries[-self.max_rows:]

        canvas_w = 760 if multimodal else self.default_width
        col_gap = 12
        cols = 1 if multimodal else (2 if len(row_entries) > 6 else 1)
        col_w = (canvas_w - self.default_padding * 2 - col_gap * (cols - 1)) // cols

        measure_draw = ImageDraw.Draw(Image.new("RGB", (canvas_w, 1), (255, 255, 255)))
        font = multimodal_font(22) if multimodal else _get_font(17)
        line_h = _line_height(measure_draw, font)

        row_layouts: List[Dict[str, Any]] = []
        for row in row_entries:
            ent_img = None
            entity_key = " ".join(str(row.get("entity", "")).lower().split())
            raw = data.entity_images.get(entity_key) or data.entity_images.get(row["key"])
            if raw is not None:
                max_image_w = min(150, col_w // 3) if multimodal else min(110, col_w // 3)
                max_image_h = 92 if multimodal else 70
                ent_img = resize_to_fit(raw, max_image_w, max_image_h)

            if multimodal:
                entity_name = str(row.get("entity") or "Unknown entity").strip()
                text = f"{entity_name}\n{row['label']}: {row['value_text']}"
            else:
                text = f"{row['label']}: {row['value_text']}"
            if multimodal:
                image_reserve = ent_img.width + 18 if ent_img else 0
                text_w = col_w - 28 - image_reserve
            else:
                text_w = col_w - 22 - (ent_img.width + 8 if ent_img else 0)
            lines = _wrap_text(measure_draw, text, font, text_w)
            if multimodal:
                text_h = len(lines) * line_h
                img_h = ent_img.height if ent_img else 0
                height = max(64, max(text_h, img_h) + 16)
            else:
                text_h = 12 + len(lines) * line_h
                img_h = ent_img.height + 8 if ent_img else 0
                height = max(48, max(text_h, img_h))
            row_layouts.append(
                {
                    **row,
                    "lines": lines,
                    "height": height,
                    "multi_value": row["change_count"] > 1,
                    "is_latest": row["latest_step"] == max_step,
                    "ent_img": ent_img,
                }
            )

        rows_h = 0
        for idx in range(0, len(row_layouts), cols):
            rows_h += max(item["height"] for item in row_layouts[idx:idx + cols]) + 8

        footer_h = 0 if multimodal else 24
        total_h = self.header_height + rows_h + self.default_padding + footer_h
        draw, img = self._make_canvas(canvas_w, total_h)
        y = self._draw_header(draw, "", data.labels, canvas_w)

        for idx in range(0, len(row_layouts), cols):
            row_chunk = row_layouts[idx:idx + cols]
            row_h = max(item["height"] for item in row_chunk)
            x = self.default_padding
            for item in row_chunk:
                fill = (242, 249, 246) if item["multi_value"] else (250, 250, 250)
                outline = (214, 226, 216) if item["multi_value"] else (224, 224, 224)
                draw.rounded_rectangle(
                    [(x, y), (x + col_w, y + row_h)],
                    radius=6,
                    fill=fill,
                    outline=outline,
                    width=1,
                )
                accent = COLOR_SUCCESS if item["multi_value"] or item["is_latest"] else COLOR_STATE_TABLE
                draw.rectangle([(x, y), (x + 5, y + row_h)], fill=accent)

                tx = x + (14 if multimodal else 12)
                if item["ent_img"] is not None and not multimodal:
                    image_y = y + (row_h - item["ent_img"].height) // 2
                    img.paste(item["ent_img"], (tx, image_y))
                    tx += item["ent_img"].width + 8

                text_block_h = len(item["lines"]) * line_h
                text_y = (
                    y + (row_h - text_block_h) // 2
                    if multimodal
                    else y + 8
                )
                for line in item["lines"]:
                    draw.text((tx, text_y), line, fill=COLOR_TEXT, font=font)
                    text_y += line_h
                if item["ent_img"] is not None and multimodal:
                    image_x = x + col_w - item["ent_img"].width - 10
                    image_y = y + (row_h - item["ent_img"].height) // 2
                    img.paste(item["ent_img"], (image_x, image_y))
                x += col_w + col_gap
            y += row_h + 8

        if not multimodal:
            self._draw_footer(draw, data, canvas_w, y + 4)
        img.info["state_table_band_count"] = 0
        img.info["state_table_max_width"] = canvas_w
        img.info["state_table_steps_per_band"] = max(1, len(row_layouts))
        img.info["entity_state_row_count"] = len(row_layouts)
        img.info["entity_state_column_count"] = cols
        return img

    def _empty_view(self, message: str) -> Image.Image:
        draw, img = self._make_canvas(self.default_width, 120)
        font = _get_font(18)
        draw.text((self.default_padding, 42), message, fill=COLOR_TEXT_LIGHT, font=font)
        return img
