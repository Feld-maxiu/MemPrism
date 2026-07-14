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
MemCompiler Agent  (Section 2.1)

Main integration: encode → plan → compile → render → task_action loop.

Wraps existing environment managers and trajectory collectors with the
MemCompiler view compilation pipeline.

Quick start::

    from agent_system.memcompiler_agent import MemCompilerAgent

    agent = MemCompilerAgent(
        event_stream=stream,
        annotator=annotator,
        compiler=compiler,
        planner=planner,
        encoder=encoder,
        task_model_fn=task_model,
    )

    action = agent.step(observation, task_goal, env_idx=0)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import torch
from PIL import Image

from agent_system.event_stream.annotator import EventAnnotator
from agent_system.event_stream.event_stream import EventStream
from agent_system.event_stream.entity_align import attach_images_to_event
from agent_system.event_stream.events import RawEvent
from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_compiler.view_types import (
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewScope,
    ViewType,
)
from agent_system.view_planner.encoder import (
    MiniLMTextEncoder,
    EventWindowSummarizer,
    GLOBAL_STATS_KEYS,
    extract_global_stats,
)


@dataclass
class MemCompilerState:
    step_count: int = 0
    last_view_action: Optional[ViewAction] = None
    last_view_image: Optional[Image.Image] = None
    cache: Dict[str, Any] = field(default_factory=dict)


class MemCompilerAgent:
    def __init__(
        self,
        event_stream: EventStream,
        annotator: EventAnnotator,
        compiler: OpticCompiler,
        planner: Optional[Any] = None,
        encoder: Optional[Any] = None,
        task_model_fn: Optional[Callable[..., str]] = None,
        summarizer: Optional[Any] = None,
        text_encoder: Optional[Any] = None,
        vision_encoder: Optional[Any] = None,
    ):
        self.stream = event_stream
        self.annotator = annotator
        self.compiler = compiler
        self.planner = planner
        self.encoder = encoder
        self.task_model_fn = task_model_fn
        self.summarizer = summarizer or EventWindowSummarizer(window_size=16, output_dim=128)
        self.text_encoder = text_encoder or MiniLMTextEncoder()
        self.vision_encoder = vision_encoder  # optional, for multimodal obs
        self._states: Dict[int, MemCompilerState] = {}

    def _get_state(self, env_idx: int) -> MemCompilerState:
        if env_idx not in self._states:
            self._states[env_idx] = MemCompilerState()
        return self._states[env_idx]

    def step(
        self,
        observation: Any,
        task_goal: str,
        env_idx: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, ViewAction, Image.Image]:
        state = self._get_state(env_idx)
        state.step_count += 1

        raw = RawEvent(
            o_t=observation,
            a_t=None,
            y_t=None,
            m_t=metadata or {},
        )
        structured = self.annotator(raw)

        # ── multimodal: crop entity images from observation ──────
        if isinstance(observation, dict) and observation.get("image") is not None:
            attach_images_to_event(structured, obs_image=observation["image"])

        self.stream.append(raw, structured, env_idx=env_idx)

        view_action = self._predict_view_action(observation, task_goal, env_idx)

        view_image = self.compiler.compile(
            self.stream,
            view_action,
            env_idx=env_idx,
            observation=str(observation),
            task_goal=task_goal,
        )

        if self.task_model_fn is not None:
            env_action = self.task_model_fn(
                observation=observation,
                goal=task_goal,
                view_image=view_image,
            )
        else:
            env_action = ""

        state.last_view_action = view_action
        state.last_view_image = view_image

        return env_action, view_action, view_image

    def record_result(
        self,
        env_action: Any,
        result: Any,
        reward: Optional[float] = None,
        env_idx: int = 0,
    ):
        raw = self.stream.get_raw(env_idx, -1)
        raw.a_t = env_action
        raw.y_t = result
        if reward is not None:
            raw.r_t = reward

        structured = self.annotator(raw)

        # ── multimodal: attach images to the completed event ─────
        if isinstance(raw.o_t, dict) and raw.o_t.get("image") is not None:
            attach_images_to_event(structured, obs_image=raw.o_t["image"])

        self.stream._structured[env_idx][-1] = structured

    def _predict_view_action(
        self,
        observation: Any,
        task_goal: str,
        env_idx: int,
    ) -> ViewAction:
        if self.planner is not None and self.encoder is not None:
            stats = extract_global_stats(self.stream, env_idx)
            stats_tensor = self._stats_to_tensor(stats)
            window_summary = self.summarizer.summarize(self.stream, env_idx)
            obs_embed = self._encode_text_input(observation)
            goal_embed = self._encode_text_input(task_goal)

            # ── multimodal: encode observation image when available ──
            img_embed: Optional[torch.Tensor] = None
            if self.vision_encoder is not None:
                obs_image = self._extract_obs_image(observation)
                if obs_image is not None:
                    img_embed = self.vision_encoder.encode(obs_image)
                    img_embed = img_embed.unsqueeze(0)  # (1, img_dim)

            z_t = self.encoder(
                obs_embed.unsqueeze(0),
                goal_embed.unsqueeze(0),
                window_summary.unsqueeze(0),
                stats_tensor.unsqueeze(0),
                img_embed=img_embed,
            )
            active_entity = self._infer_active_entity(observation, env_idx)
            return self.planner.predict(z_t, active_entity=active_entity, greedy=True)

        return ViewAction(
            view_type=ViewType.TEMPORAL_TRACE,
            scope=ViewScope(
                time_window=TimeWindow.K1,
                outcome_filter=OutcomeFilter.ALL,
            ),
            granularity=Granularity.MEDIUM,
        )

    @staticmethod
    def _extract_obs_image(observation: Any) -> Optional[Any]:
        """Extract a PIL image from various observation formats.

        Returns None when no image is present (text-only environments).
        """
        if isinstance(observation, Image.Image):
            return observation
        if isinstance(observation, dict):
            # {"image": PIL.Image, "text": ...}
            img = observation.get("image")
            if isinstance(img, Image.Image):
                return img
            # {"head_rgb": numpy_array}  (EB-ALFRED format)
            np_img = observation.get("head_rgb")
            if np_img is not None:
                try:
                    import numpy as np
                    if isinstance(np_img, np.ndarray):
                        return Image.fromarray(np_img)
                except ImportError:
                    pass
        return None

    def _encode_text_input(self, value: Any) -> torch.Tensor:
        """Encode observation/goal text, with sensible fallback for dict obs."""
        text = self._build_text_observation(value)
        encoded = self.text_encoder.encode(text)
        if not torch.is_tensor(encoded):
            encoded = torch.tensor(encoded, dtype=torch.float32)
        return encoded.to(dtype=torch.float32)

    @staticmethod
    def _build_text_observation(value: Any) -> str:
        """Build a meaningful text string from various observation formats.

        For plain strings, returns as-is.  For dict observations with a
        ``"text"`` key, returns that text.  For image-only dicts (e.g.
        EB-ALFRED), returns a compact scene summary instead of the useless
        default ``str(dict)``.
        """
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            text = value.get("text")
            if isinstance(text, str) and text.strip():
                return text.strip()
            # image-only observation: build a lightweight scene summary
            parts: List[str] = []
            visible = value.get("visible_objs") or value.get("visible_objects")
            if isinstance(visible, (list, tuple)):
                parts.append("visible: " + ", ".join(str(o) for o in visible))
            held = value.get("held_object")
            if held:
                parts.append(f"holding: {held}")
            last_feedback = value.get("last_feedback")
            if last_feedback:
                parts.append(str(last_feedback))
            if parts:
                return "; ".join(parts)
            # last resort: return empty string rather than str(dict)
            return ""
        return str(value)

    def _infer_active_entity(self, observation: Any, env_idx: int) -> Optional[str]:
        observation_text = "" if observation is None else str(observation).lower()
        _, structured_events = self.stream.get_env_stream(env_idx)
        for se in reversed(structured_events):
            if se is None:
                continue
            entity = getattr(se, "entity", None)
            if entity and entity.lower() in observation_text:
                return entity
        for se in reversed(structured_events):
            if se is None:
                continue
            entity = getattr(se, "entity", None)
            if entity:
                return entity
        return None

    @staticmethod
    def _stats_to_tensor(stats: Dict[str, float]) -> torch.Tensor:
        return torch.tensor([
            float(stats.get(key, 0.0)) for key in GLOBAL_STATS_KEYS
        ], dtype=torch.float32)

    @property
    def state(self) -> Dict[int, MemCompilerState]:
        return self._states
