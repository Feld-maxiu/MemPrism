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

"""VLM-friendly action-effect renderer."""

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


class ActionEffectRenderer(BaseRenderer):
    """Render grouped action attempts as attribute-level effect cards."""

    view_type = "action_effect"
    max_entries = 12

    @staticmethod
    def _attempt_outcome(attempt: Dict[str, Any]) -> str:
        display_outcome = attempt.get("display_outcome")
        if display_outcome:
            return str(display_outcome)
        return outcome_label(attempt.get("outcome", ""), attempt.get("tags", []))

    @classmethod
    def _card_outcome(cls, entry: Dict[str, Any]) -> str:
        attempts = entry.get("attempts") or []
        if any(cls._attempt_outcome(a) == "exception" for a in attempts):
            return "exception"
        if any(
            cls._attempt_outcome(a) in {"no_observed_change", "unproductive_repeat"}
            for a in attempts
        ):
            return "no_observed_change"
        return str(entry.get("display_outcome") or outcome_label(entry.get("outcome", ""), entry.get("tags", [])))

    @staticmethod
    def _effect_text(effect: Dict[str, Any]) -> str:
        path = str(effect.get("path") or effect.get("key") or "-")
        if "." in path:
            path = path.split(".", 1)[1]
        new_value = effect.get("new_value")
        old_value = effect.get("old_value")
        if new_value not in (None, ""):
            return f"{path} -> {new_value}"
        if old_value not in (None, ""):
            return f"{path} was {old_value}"
        return path

    def _merge_consecutive_attempts(self, attempts: List[Dict]) -> List[Dict]:
        if not attempts:
            return []

        mergeable_outcomes = {"no_observed_change", "unproductive_repeat", "exception"}

        merged = []
        current_group = [attempts[0]]

        for attempt in attempts[1:]:
            cur_label = self._attempt_outcome(current_group[-1])
            new_label = self._attempt_outcome(attempt)

            if cur_label == new_label and cur_label in mergeable_outcomes:
                current_group.append(attempt)
            else:
                merged.append({"group": current_group, "merged": len(current_group) > 1})
                current_group = [attempt]

        merged.append({"group": current_group, "merged": len(current_group) > 1})
        return merged

    @staticmethod
    def _format_step_range(steps: List[int]) -> str:
        labels = [display_step_label(s) for s in steps]
        if len(labels) == 0:
            return ""
        if len(labels) == 1:
            return labels[0]
        consecutive = all(
            int(steps[i]) + 1 == int(steps[i + 1]) for i in range(len(steps) - 1)
        )
        if consecutive:
            return f"{labels[0]}-{labels[-1]}"
        if len(labels) == 2:
            return f"{labels[0]} and {labels[1]}"
        return ", ".join(labels[:-1]) + f" and {labels[-1]}"

    def _attempt_text(self, attempt: Dict[str, Any]) -> str:
        merged_count = attempt.get("_merged_count", 0)
        attempt_no = attempt.get("attempt", "?")
        all_effects = attempt.get("effects") or []
        effects = [effect for effect in all_effects if effect and effect.get("observed_change", True)]
        outcome = self._attempt_outcome(attempt)

        if merged_count > 1:
            step_text = attempt.get("_step_text", "")
            attempt_prefix = f"attempts {attempt_no}"
        else:
            step = attempt.get("step", "?")
            step_text = f"step {display_step_label(step)}"
            attempt_prefix = f"attempt {attempt_no}"

        if outcome == "exception":
            suffix = f" (x{merged_count})" if merged_count > 1 else ""
            return f"{attempt_prefix} ({step_text}) -> exception{suffix}"
        if outcome in {"no_observed_change", "unproductive_repeat"}:
            suffix = f" (x{merged_count})" if merged_count > 1 else ""
            return f"{attempt_prefix} ({step_text}) -> no_observed_change{suffix}"

        effect_bits = [self._effect_text(effect) for effect in effects]
        if effect_bits:
            return f"{attempt_prefix} ({step_text}) -> state_change: " + "; ".join(effect_bits)
        return f"{attempt_prefix} ({step_text}) -> state_change"

    def render(self, data: IntermediateStruct) -> Image.Image:
        entries = data.entries
        if not entries:
            return self._empty_view(BaseRenderer._empty_message(data, "No action outcomes to show."))

        multimodal = bool(data.entity_images)
        width = 760 if multimodal else self.default_width
        pad = 16 if multimodal else 20
        card_w = width - pad * 2
        body_w = card_w - 32
        title_w = card_w - 28
        title_font = multimodal_font(22) if multimodal else _get_font(18)
        body_font = multimodal_font(20) if multimodal else _get_font(16)
        note_font = multimodal_font(17) if multimodal else _get_font(14)
        measure = ImageDraw.Draw(Image.new("RGB", (width, 1), (255, 255, 255)))

        def _entry_priority(entry: Dict[str, Any]) -> tuple[int, int]:
            attempts = entry.get("attempts") or []
            outcomes = [self._attempt_outcome(attempt) for attempt in attempts]
            has_exception = "exception" in outcomes
            has_repeat_issue = any(label in {"no_observed_change", "unproductive_repeat"} for label in outcomes)
            count = int(entry.get("count", len(attempts)) or len(attempts))
            action_group = str(entry.get("action_group") or entry.get("action_type") or "").lower()
            is_navigation = action_group in {"go", "look"}
            if has_exception or has_repeat_issue or count > 1:
                bucket = 0
            elif is_navigation:
                bucket = 2
            else:
                bucket = 1
            return (bucket, -int(entry.get("step", 0) or 0))

        ordered_entries = sorted(entries, key=_entry_priority)
        shown_entries = ordered_entries[:self.max_entries]
        omitted = max(0, len(entries) - len(shown_entries))
        highlights = set(data.highlights)

        layouts: List[Dict[str, Any]] = []
        total_h = 14
        if omitted:
            total_h += line_height(measure, note_font, pad=3) + 8

        for display_idx, entry in enumerate(shown_entries):
            original_idx = entries.index(entry) if entry in entries else display_idx
            attempts = entry.get("attempts") or []
            entity = str(entry.get("entity") or "").strip()
            action_group = str(entry.get("action_group") or entry.get("action_type") or entry.get("action") or "-")
            title_text = f"{action_group} + {entity}" if entity and entity != "unknown" else action_group
            count = int(entry.get("count", len(attempts)) or len(attempts))
            if count > len(attempts):
                title_text = f"{title_text} ({count} attempts)"
            elif count > 1:
                title_text = f"{title_text} ({count} attempts)"

            ent_img = None
            if entity:
                entity_key = " ".join(entity.lower().split())
                raw = data.entity_images.get(entity_key)
                if raw is not None:
                    ent_img = resize_to_fit(raw, 150, 96)

            if multimodal:
                image_reserve = ent_img.width + 18 if ent_img else 0
                text_w = body_w - image_reserve
                title_lines = wrap_text(measure, title_text, title_font, text_w)
                attempt_body_w = text_w
            else:
                title_lines = wrap_text(measure, title_text, title_font, title_w)
                attempt_body_w = body_w - (ent_img.width + 8 if ent_img else 0)
            title_h = wrapped_text_height(measure, title_lines, title_font, pad=3)
            attempt_layouts: List[List[str]] = []
            attempt_h = 0
            recent_attempts = attempts[-8:] if attempts else []
            if recent_attempts:
                merged_groups = self._merge_consecutive_attempts(recent_attempts)
                for mg in merged_groups:
                    group = mg["group"]
                    if mg["merged"] and len(group) > 1:
                        step_list = [a["step"] for a in group]
                        representative = {
                            "attempt": f"{group[0]['attempt']}-{group[-1]['attempt']}",
                            "step": group[-1]["step"],
                            "outcome": group[-1]["outcome"],
                            "effects": group[-1].get("effects", []),
                            "tags": group[-1].get("tags", []),
                            "_merged_count": len(group),
                            "_step_text": f"steps {self._format_step_range(step_list)}",
                        }
                        attempt_lines = wrap_text(measure, self._attempt_text(representative), body_font, attempt_body_w)
                    else:
                        attempt_lines = wrap_text(measure, self._attempt_text(group[0]), body_font, attempt_body_w)
                    attempt_layouts.append(attempt_lines)
                    attempt_h += wrapped_text_height(measure, attempt_lines, body_font, pad=3) + 4
            else:
                fallback_lines = wrap_text(measure, str(entry.get("consequence") or "-"), body_font, attempt_body_w)
                attempt_layouts.append(fallback_lines)
                attempt_h += wrapped_text_height(measure, fallback_lines, body_font, pad=3) + 4
            if multimodal:
                text_block_h = title_h + 6 + attempt_h
                image_h = ent_img.height if ent_img else 0
                card_h = 28 + max(text_block_h, image_h)
            else:
                card_h = 20 + title_h + max(
                    attempt_h, ent_img.height if ent_img else 0) + 8

            layouts.append({
                "entry": entry,
                "index": original_idx,
                "title_lines": title_lines,
                "attempt_lines": attempt_layouts,
                "height": card_h,
                "highlight": original_idx in highlights,
                "ent_img": ent_img,
            })
            total_h += card_h + 6

        total_h += 8 if multimodal else 10
        draw, img = self._make_canvas(width, total_h)
        y = 14

        if omitted:
            draw.text(
                (pad, y),
                f"Showing most recent {len(shown_entries)} of {len(entries)} action outcomes.",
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
            outcome = self._card_outcome(entry)
            draw.rounded_rectangle(
                [(pad, y), (pad + 8, y + item["height"])],
                radius=4,
                fill=outcome_color(outcome),
            )

            text_y = y + (10 if multimodal else 8)
            text_y = draw_wrapped_text(
                draw,
                (pad + 18, text_y),
                item["title_lines"],
                title_font,
                fill=COLOR_TEXT,
                line_pad=3,
            )
            text_y += 4 if multimodal else 2

            attempt_x = pad + 18
            if item["ent_img"] is not None and not multimodal:
                img.paste(item["ent_img"], (attempt_x, text_y))
                attempt_x += item["ent_img"].width + 8

            for attempt_lines in item["attempt_lines"]:
                text_y = draw_wrapped_text(
                    draw,
                    (attempt_x, text_y),
                    attempt_lines,
                    body_font,
                    fill=COLOR_TEXT,
                    line_pad=3,
                )
                text_y += 1
            if item["ent_img"] is not None and multimodal:
                image_x = pad + card_w - item["ent_img"].width - 10
                image_y = y + (item["height"] - item["ent_img"].height) // 2
                img.paste(item["ent_img"], (image_x, image_y))
            y += item["height"] + 6

        if not multimodal:
            self._draw_footer(draw, data, width, y)
        return img

    def _empty_view(self, message: str) -> Image.Image:
        draw, img = self._make_canvas(self.default_width, 120)
        font = _get_font(18)
        draw.text((self.default_padding, 42), message, fill=COLOR_TEXT_LIGHT, font=font)
        return img
