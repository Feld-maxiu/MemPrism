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

"""Attach phi-model entity crops to structured events."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from PIL import Image

from .events import EntityBBox, StructuredEvent


def extract_entity_images(
    obs_image: Image.Image,
    entities: List[EntityBBox],
    margin: int = 0,
    min_size: int = 2,
) -> Dict[str, Image.Image]:
    """Crop valid axis-aligned entity regions from an observation image."""
    if not entities or not isinstance(obs_image, Image.Image):
        return {}

    result: Dict[str, Image.Image] = {}
    w, h = obs_image.size
    minimum = max(1, int(min_size))

    for bbox in entities:
        if not bbox.entity:
            continue
        xs = [bbox.x1, bbox.x2, bbox.x3, bbox.x4]
        ys = [bbox.y1, bbox.y2, bbox.y3, bbox.y4]
        if not all(math.isfinite(float(value)) for value in xs + ys):
            continue
        x_min = max(0, math.floor(min(xs)) - margin)
        y_min = max(0, math.floor(min(ys)) - margin)
        x_max = min(w, math.ceil(max(xs)) + margin)
        y_max = min(h, math.ceil(max(ys)) + margin)

        if x_max - x_min < minimum or y_max - y_min < minimum:
            continue

        crop = obs_image.crop((x_min, y_min, x_max, y_max))
        entity = " ".join(str(bbox.entity).strip().split())
        if entity:
            result[entity] = crop

    return result


def attach_images_to_event(
    event: StructuredEvent,
    obs_image: Optional[Image.Image] = None,
    margin: int = 0,
    min_size: int = 2,
) -> StructuredEvent:
    """Mutate an event with its observation image and valid entity crops."""
    if obs_image is not None:
        event.obs_image = obs_image
    event.entity_images = extract_entity_images(
        obs_image, event.entities, margin=margin, min_size=min_size,
    )
    return event
