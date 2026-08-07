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
C_opt: Optical view compiler  (Section 2.5)

Three-stage pipeline:
  C_ext  — deterministic structured extractor
  C_ref  — neural refinement (temp=0)
  R      — optical renderer

C_opt(E_σ, τ, γ) → V_t  (PIL.Image)

Deterministic: C_ext and R are pure functions; C_ref uses temp=0.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from PIL import Image

from agent_system.event_stream.event_stream import EventStream

from .view_types import (
    Granularity,
    ViewAction,
    ViewType,
)
from .extractors.base import IntermediateStruct
from .extractors import (
    TemporalTraceExtractor,
    EntityStateExtractor,
    ActionEffectExtractor,
    DependencyChainExtractor,
)
from .refiner import EventRefiner, get_noop_refiner
from .renderers import (
    TemporalTraceRenderer,
    EntityStateRenderer,
    ActionEffectRenderer,
    DependencyChainRenderer,
)


def _collect_multimodal_images(
    data: IntermediateStruct,
    events: List[Any],
) -> None:
    """Attach event images to the renderer input."""
    for fallback_step, event in enumerate(events):
        obs_img = None
        if event is not None:
            obs_img = getattr(event, "obs_image", None)
            if obs_img is None:
                raw_observation = getattr(event, "o_t", None)
                if isinstance(raw_observation, dict):
                    obs_img = raw_observation.get("image")

        data.obs_images.append(obs_img)
        if obs_img is not None:
            data.obs_images_by_step[_event_step(event, fallback_step)] = obs_img

        ent_imgs = getattr(event, "entity_images", None) if event is not None else None
        if ent_imgs:
            for name, img in ent_imgs.items():
                key = _normalize_text(name)
                if key and img is not None:
                    data.entity_images[key] = img


# Render-stage entity hints
# ===========================================================================

def _apply_entity_highlights(
    data: IntermediateStruct,
    active_entity: Optional[str] = None,
    observation: Optional[str] = None,
    task_goal: Optional[str] = None,
) -> IntermediateStruct:
    """Highlight entity-overlapping entries without filtering the view."""
    context = " ".join(
        str(x).lower() for x in (observation, task_goal) if x is not None
    )
    active = active_entity.lower() if active_entity else None

    original_highlights = set(data.highlights)
    highlighted = set(original_highlights)
    for idx, entry in enumerate(data.entries):
        entity_values = [
            entry.get("entity"),
            entry.get("object"),
        ]
        for value in entity_values:
            if value is None:
                continue
            text = str(value).strip()
            if not text:
                continue
            text_lower = text.lower()
            if (active and text_lower == active) or (
                context and text_lower in context
            ):
                highlighted.add(idx)
                break

    if highlighted != original_highlights:
        data.highlights = sorted(highlighted)
        data.summary["entity_hint_highlights"] = len(highlighted - original_highlights)
    return data


# ===========================================================================
# Extractor registry
# ===========================================================================

_EXTRACTORS = {
    ViewType.TEMPORAL_TRACE: TemporalTraceExtractor(),
    ViewType.ACTION_EFFECT: ActionEffectExtractor(),
    ViewType.ENTITY_STATE: EntityStateExtractor(),
    ViewType.DEPENDENCY_CHAIN: DependencyChainExtractor(),
}

_RENDERERS = {
    ViewType.TEMPORAL_TRACE: TemporalTraceRenderer(),
    ViewType.ACTION_EFFECT: ActionEffectRenderer(),
    ViewType.ENTITY_STATE: EntityStateRenderer(),
    ViewType.DEPENDENCY_CHAIN: DependencyChainRenderer(),
}


def _materialize_events(raw_events: List[Any], structured_events: List[Any]) -> List[Any]:
    """Use structured events where available, falling back to raw events."""
    return [
        se if se is not None else re
        for re, se in zip(raw_events, structured_events)
    ]


_TASK_TERM_STOPWORDS = {
    "your", "task", "is", "to", "put", "place", "move", "take", "pick",
    "up", "open", "close", "go", "goto", "look", "at", "examine",
    "inspect", "use", "clean", "heat", "cool", "find", "with", "and",
    "then", "in", "into", "on", "onto", "from", "of", "the", "a", "an",
    "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "some", "all", "for", "under", "inside", "near", "by",
}


def _normalize_text(value: Any) -> str:
    return " ".join(str(value or "").lower().strip().split())


def _task_goal_terms(task_goal: Optional[str]) -> List[str]:
    goal = _normalize_text(task_goal)
    if not goal:
        return []
    terms: List[str] = []
    for match in re.finditer(r"[a-z]+(?:\s+\d+)?", goal, re.IGNORECASE):
        term = _normalize_text(match.group(0))
        if not term or term in _TASK_TERM_STOPWORDS:
            continue
        if len(term) < 3 and term not in {"cd", "tv"}:
            continue
        terms.append(term)
        if term.endswith("s") and len(term) > 3:
            terms.append(term[:-1])
    return [term for term in dict.fromkeys(terms) if term]


def _contains_task_term(text: Any, terms: List[str]) -> bool:
    value = _normalize_text(text)
    if not value:
        return False
    return any(
        re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", value, re.IGNORECASE)
        for term in terms
    )


def _safe_get(obj: Any, attr: str, default: Any = None) -> Any:
    if hasattr(obj, attr):
        return getattr(obj, attr, default)
    if isinstance(obj, dict):
        return obj.get(attr, default)
    return default


def _event_step(obj: Any, fallback: int) -> int:
    value = _safe_get(obj, "step_idx", None)
    if value is None:
        value = _safe_get(obj, "time", fallback)
    try:
        numeric = float(value)
        if numeric.is_integer():
            return int(numeric)
    except (TypeError, ValueError):
        pass
    return int(fallback)


def _event_key(obj: Any, fallback: int) -> Tuple[int, str, str]:
    return (
        _event_step(obj, fallback),
        _normalize_text(_safe_get(obj, "raw_action", _safe_get(obj, "a_t", ""))),
        _normalize_text(_safe_get(obj, "entity", "")),
    )


def _event_text_for_task_match(obj: Any) -> str:
    parts = [
        _safe_get(obj, "entity", ""),
        _safe_get(obj, "raw_action", ""),
        _safe_get(obj, "action_label", ""),
        _safe_get(obj, "a_t", ""),
        _safe_get(obj, "y_t", ""),
        _safe_get(obj, "result", ""),
    ]
    for sd in _safe_get(obj, "delta_s", []) or []:
        parts.extend([
            _safe_get(sd, "key", ""),
            _safe_get(sd, "old_value", ""),
            _safe_get(sd, "new_value", ""),
        ])
    return " ".join(str(part) for part in parts if part not in (None, ""))


def _merge_events_by_step(primary: List[Any], extras: List[Any]) -> List[Tuple[int, Any]]:
    merged: List[Any] = []
    seen = set()
    for idx, ev in enumerate(primary + extras):
        key = _event_key(ev, idx)
        if key in seen:
            continue
        seen.add(key)
        merged.append(ev)
    return sorted(enumerate(merged), key=lambda item: (_event_step(item[1], item[0]), item[0]))


def _merge_task_relevant_events(
    events: List[Any],
    stream: EventStream,
    env_idx: int,
    task_goal: Optional[str],
) -> List[Any]:
    terms = _task_goal_terms(task_goal)
    if not terms:
        return events

    raw_all, structured_all = stream.get_env_stream(env_idx)
    all_events = _materialize_events(raw_all, structured_all)
    task_events = [
        ev for ev in all_events
        if _contains_task_term(_event_text_for_task_match(ev), terms)
    ]
    return [ev for _, ev in _merge_events_by_step(events, task_events)]


def _ensure_dependency_chain_current_context(
    events: List[Any],
    stream: EventStream,
    env_idx: int,
    view_action: ViewAction,
) -> List[Any]:
    if view_action.view_type != ViewType.DEPENDENCY_CHAIN:
        return events

    raw_all, structured_all = stream.get_env_stream(env_idx)
    all_events = _materialize_events(raw_all, structured_all)
    if not all_events:
        return events

    current_context = all_events[-2:]
    return [ev for _, ev in _merge_events_by_step(events, current_context)]


def _attach_unfiltered_recent_events(
    data: IntermediateStruct,
    extractor: Any,
    stream: EventStream,
    view_action: ViewAction,
    env_idx: int,
    task_goal: Optional[str] = None,
) -> IntermediateStruct:
    return data


# ===========================================================================
# OpticCompiler  C_opt
# ===========================================================================

class OpticCompiler:
    """C_opt : EventStream × ViewAction → PIL.Image

    Parameters
    ----------
    model_fn : callable or None
        A ``(prompt: str) -> str`` function for C_ref.  When None, the
        refiner is a no-op and the compiler runs without a model.
    """

    def __init__(
        self,
        model_fn: Optional[Callable[[str], str]] = None,
    ):
        self._refiner = EventRefiner(model_fn) if model_fn else get_noop_refiner()

    def _compose_data(
        self,
        stream: EventStream,
        view_action: ViewAction,
        env_idx: int,
        observation: Optional[str],
        task_goal: Optional[str],
        include_scope_summary: bool,
    ) -> IntermediateStruct:
        """Build the relation-specific intermediate structure without rendering."""
        scope_filter = view_action.scope.to_scope_filter()
        raw_events, structured_events = scope_filter.apply(
            stream, env_idx=env_idx
        ).get_env_stream(0)

        events = _materialize_events(raw_events, structured_events)
        events = _merge_task_relevant_events(events, stream, env_idx, task_goal)
        events = _ensure_dependency_chain_current_context(
            events, stream, env_idx, view_action
        )

        extractor = _EXTRACTORS[view_action.view_type]
        data = extractor.extract(
            events,
            granularity=view_action.granularity,
            observation=observation,
            task_goal=task_goal,
        )
        if include_scope_summary:
            data.summary["outcome_filter"] = str(view_action.scope.outcome_filter)
            data.summary["time_window"] = str(view_action.scope.time_window)

        _collect_multimodal_images(data, events)
        data = self._refiner.refine(data)
        data = _apply_entity_highlights(
            data,
            active_entity=view_action.scope.active_entity,
            observation=observation,
            task_goal=task_goal,
        )
        return _attach_unfiltered_recent_events(
            data,
            extractor,
            stream,
            view_action,
            env_idx,
            task_goal,
        )

    def compose(
        self,
        stream: EventStream,
        view_action: ViewAction,
        env_idx: int = 0,
        observation: Optional[str] = None,
        task_goal: Optional[str] = None,
    ) -> IntermediateStruct:
        """Compose a relational working-memory structure without rendering it."""
        return self._compose_data(
            stream,
            view_action,
            env_idx,
            observation,
            task_goal,
            include_scope_summary=True,
        )

    # ------------------------------------------------------------------
    def compile(
        self,
        stream: EventStream,
        view_action: ViewAction,
        env_idx: int = 0,
        observation: Optional[str] = None,
        task_goal: Optional[str] = None,
    ) -> Image.Image:
        """Compile an optical view from the event stream.

        Pipeline: Filter → Extract → Refine → Render

        Parameters
        ----------
        stream : EventStream
            The source event stream.
        view_action : ViewAction
            The view action (τ, σ, γ) to compile.
        env_idx : int
            Which environment's stream to read from.
        observation : str or None
            Current observation o_t (for causal chain backtracking origin).
        task_goal : str or None
            Task goal g (for causal chain relevance).

        Returns
        -------
        PIL.Image
            The rendered optical view V_t.
        """
        data = self._compose_data(
            stream,
            view_action,
            env_idx,
            observation,
            task_goal,
            include_scope_summary=True,
        )
        renderer = _RENDERERS[view_action.view_type]
        return renderer.render(data)

    # ------------------------------------------------------------------
    def compile_with_data(
        self,
        stream: EventStream,
        view_action: ViewAction,
        env_idx: int = 0,
        observation: Optional[str] = None,
        task_goal: Optional[str] = None,
    ) -> Tuple[Image.Image, IntermediateStruct]:
        """Compile and also return the intermediate struct (for debugging)."""
        data = self._compose_data(
            stream,
            view_action,
            env_idx,
            observation,
            task_goal,
            include_scope_summary=False,
        )
        renderer = _RENDERERS[view_action.view_type]
        return renderer.render(data), data

    # ------------------------------------------------------------------
    def estimate_tokens(
        self,
        stream: EventStream,
        view_action: ViewAction,
        env_idx: int = 0,
        patch_size: int = 14,
    ) -> float:
        """Estimate visual token count from the renderer's actual dimensions.

        Runs deterministic C_ext and R (no model/refiner call) and estimates
        the number of vision-encoder patches the rendered image would consume.

        For a ViT-L/14 encoder: patches ≈ (W/patch) × (H/patch).

        Parameters
        ----------
        stream : EventStream
        view_action : ViewAction
        env_idx : int
        patch_size : int
            Vision encoder patch size (default 14 for ViT-L/14).

        Returns
        -------
        float
            Estimated number of visual tokens.
        """
        scope_filter = view_action.scope.to_scope_filter()
        raw_events, structured_events = scope_filter.apply(
            stream, env_idx=env_idx
        ).get_env_stream(0)

        events = _materialize_events(raw_events, structured_events)
        events = _ensure_dependency_chain_current_context(events, stream, env_idx, view_action)

        extractor = _EXTRACTORS[view_action.view_type]
        data = extractor.extract(
            events,
            granularity=view_action.granularity,
        )
        data = _attach_unfiltered_recent_events(data, extractor, stream, view_action, env_idx)

        renderer = _RENDERERS[view_action.view_type]
        image = renderer.render(data)

        patches_w = max(1, math.ceil(image.width / patch_size))
        patches_h = max(1, math.ceil(image.height / patch_size))

        return float(patches_w * patches_h)

    # ------------------------------------------------------------------
    @property
    def refiner(self) -> EventRefiner:
        return self._refiner
