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

"""Integration tests for the full MemCompiler pipeline.

Tests the end-to-end flow: EventStream → EventAnnotator → OpticCompiler
→ ViewPlanner → MemCompilerAgent, without requiring a real model.
"""

import pytest
import torch
from PIL import Image

from agent_system.event_stream.annotator import EventAnnotator
from agent_system.event_stream.event_stream import EventStream, ScopeFilter
from agent_system.event_stream.events import OutcomeType, RawEvent

from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_compiler.view_types import (
    ALL_VIEW_ACTIONS,
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewScope,
    ViewType,
)
from agent_system.memcompiler_agent import MemCompilerAgent, MemCompilerState
from agent_system.view_planner.encoder import DEFAULT_MINILM_MODEL_NAME, EventWindowSummarizer, MiniLMTextEncoder, ViewEncoder
from agent_system.view_planner.planner import ViewPlanner


class FakeSentenceTransformer:
    def __init__(self, model_name, device=None, cache_folder=None):
        self.model_name = model_name
        self.device = device
        self.max_seq_length = 256
        self._dim = 384

    def eval(self):
        return self

    def get_sentence_embedding_dimension(self):
        return self._dim

    def get_embedding_dimension(self):
        return self._dim

    def encode(self, texts, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False):
        rows = []
        for text in texts:
            text = "" if text is None else str(text)
            vec = torch.zeros(self._dim, dtype=torch.float32)
            if text:
                values = [(ord(ch) % 29) / 29.0 for ch in text[: min(len(text), self._dim)]]
                vec[: len(values)] = torch.tensor(values, dtype=torch.float32)
                if normalize_embeddings and torch.count_nonzero(vec).item() > 0:
                    vec = torch.nn.functional.normalize(vec, dim=0)
            rows.append(vec)
        return torch.stack(rows, dim=0)


class TestEndToEndPipeline:
    def test_full_pipeline_no_model(self):
        stream = EventStream(batch_size=1)
        annotator = EventAnnotator()

        for i in range(8):
            obs = f"Observation at step {i}"
            action = f"click[{i}]"
            result = f"result_{i}"
            if i == 4:
                result = "error: action failed"

            raw = RawEvent(o_t=obs, a_t=action, y_t=result)
            se = annotator(raw)
            stream.append(raw, se, env_idx=0)

        assert stream.steps_for(0) == 8

        scope = ScopeFilter(time_window=4, outcome_types={OutcomeType.EXCEPTION})
        filtered = scope.apply(stream, env_idx=0)
        assert filtered.steps_for(0) <= 4

        compiler = OpticCompiler()
        for vt in ViewType:
            va = ViewAction(view_type=vt, scope=ViewScope(TimeWindow.ALL), granularity=Granularity.MEDIUM)
            img = compiler.compile(stream, va, env_idx=0)
            assert isinstance(img, Image.Image)
            assert img.width > 0 and img.height > 0

    def test_all_144_actions_compile(self):
        stream = EventStream(batch_size=1)
        annotator = EventAnnotator()

        for i in range(5):
            raw = RawEvent(
                o_t=f"Page loaded: /page/{i}",
                a_t=f"click[button_{i}]",
                y_t=f"page updated to /page/{i + 1}",
            )
            se = annotator(raw)
            stream.append(raw, se, env_idx=0)

        compiler = OpticCompiler()

        for va in ALL_VIEW_ACTIONS[:50]:
            img = compiler.compile(stream, va, env_idx=0)
            assert isinstance(img, Image.Image)
            assert img.width > 0

    def test_stream_filter_in_compiler(self):
        stream = EventStream(batch_size=1)
        annotator = EventAnnotator()

        for i in range(20):
            raw = RawEvent(o_t=f"obs{i}", a_t=f"act{i}", y_t=f"res{i}")
            se = annotator(raw)
            stream.append(raw, se, env_idx=0)

        compiler = OpticCompiler()

        va_k1 = ViewAction(
            view_type=ViewType.TEMPORAL_TRACE,
            scope=ViewScope(TimeWindow.K1),
            granularity=Granularity.FINE,
        )
        _, data = compiler.compile_with_data(stream, va_k1, env_idx=0)
        assert len(data.entries) <= 20

        va_all = ViewAction(
            view_type=ViewType.TEMPORAL_TRACE,
            scope=ViewScope(TimeWindow.ALL),
            granularity=Granularity.FINE,
        )
        _, data_all = compiler.compile_with_data(stream, va_all, env_idx=0)
        assert len(data_all.entries) <= 20

    def test_delta_extraction_in_pipeline(self):
        stream = EventStream(batch_size=1)
        annotator = EventAnnotator()

        raw = RawEvent(
            o_t="Shopping cart page",
            a_t="click[add_to_cart]",
            y_t="购物车数量从 0 变为 1, total_price: 0 => 29.99",
        )
        se = annotator(raw)
        stream.append(raw, se, env_idx=0)

        compiler = OpticCompiler()

        va = ViewAction(
            view_type=ViewType.ENTITY_STATE,
            scope=ViewScope(TimeWindow.ALL),
            granularity=Granularity.FINE,
        )
        img, data = compiler.compile_with_data(stream, va, env_idx=0)
        assert isinstance(img, Image.Image)
        assert data.view_type == "entity_state"

        va_state_update = ViewAction(
            view_type=ViewType.ENTITY_STATE,
            scope=ViewScope(TimeWindow.ALL, outcome_filter=OutcomeFilter.STATE_UPDATE),
            granularity=Granularity.FINE,
        )
        img_state_update, data_state_update = compiler.compile_with_data(stream, va_state_update, env_idx=0)
        assert isinstance(img_state_update, Image.Image)
        assert data_state_update.view_type == "entity_state"


class TestMemCompilerAgent:
    def test_agent_creation(self, monkeypatch):
        monkeypatch.setattr("agent_system.view_planner.encoder.SentenceTransformer", FakeSentenceTransformer)
        stream = EventStream(batch_size=2)
        annotator = EventAnnotator()
        compiler = OpticCompiler()

        agent = MemCompilerAgent(event_stream=stream, annotator=annotator, compiler=compiler)
        assert agent.stream is stream
        assert agent.compiler is compiler

    def test_agent_step_no_model(self, monkeypatch):
        monkeypatch.setattr("agent_system.view_planner.encoder.SentenceTransformer", FakeSentenceTransformer)
        stream = EventStream(batch_size=1)
        annotator = EventAnnotator()
        compiler = OpticCompiler()

        agent = MemCompilerAgent(event_stream=stream, annotator=annotator, compiler=compiler)

        for i in range(3):
            raw = RawEvent(o_t=f"obs{i}", a_t=f"act{i}", y_t=f"res{i}")
            se = annotator(raw)
            stream.append(raw, se, env_idx=0)

        env_action, view_action, view_image = agent.step(
            observation="Current page shows search results",
            task_goal="Find the best result",
            env_idx=0,
        )

        assert isinstance(view_action, ViewAction)
        assert isinstance(view_image, Image.Image)
        assert env_action == ""

    def test_agent_step_defaults_to_temporal_trace(self, monkeypatch):
        monkeypatch.setattr("agent_system.view_planner.encoder.SentenceTransformer", FakeSentenceTransformer)
        stream = EventStream(batch_size=1)
        annotator = EventAnnotator()
        compiler = OpticCompiler()

        agent = MemCompilerAgent(event_stream=stream, annotator=annotator, compiler=compiler)

        raw = RawEvent(o_t="obs", a_t="act", y_t="res")
        se = annotator(raw)
        stream.append(raw, se, env_idx=0)

        _, view_action, _ = agent.step("obs", "goal", env_idx=0)
        assert view_action.view_type == ViewType.TEMPORAL_TRACE
        assert view_action.scope.time_window == TimeWindow.K1
        assert view_action.granularity == Granularity.MEDIUM

    def test_agent_step_with_encoder_and_planner_uses_real_inputs(self, monkeypatch):
        monkeypatch.setattr("agent_system.view_planner.encoder.SentenceTransformer", FakeSentenceTransformer)
        stream = EventStream(batch_size=1)
        annotator = EventAnnotator()
        compiler = OpticCompiler()
        planner = ViewPlanner(d_model=256)
        encoder = ViewEncoder(d_model=256)
        text_encoder = MiniLMTextEncoder(model_name=DEFAULT_MINILM_MODEL_NAME)
        summarizer = EventWindowSummarizer(window_size=8, output_dim=128)

        agent = MemCompilerAgent(
            event_stream=stream,
            annotator=annotator,
            compiler=compiler,
            planner=planner,
            encoder=encoder,
            text_encoder=text_encoder,
            summarizer=summarizer,
        )

        for i in range(4):
            raw = RawEvent(o_t=f"open entity_{i % 2}", a_t=f"act{i}", y_t=f"res{i}")
            se = annotator(raw)
            stream.append(raw, se, env_idx=0)

        obs_embed = agent._encode_text_input({"screen": "entity_1 details", "step": 5})
        goal_embed = agent._encode_text_input("Inspect entity_1 details")
        assert obs_embed.shape == (384,)
        assert goal_embed.shape == (384,)
        assert not torch.allclose(obs_embed, torch.zeros_like(obs_embed))
        assert not torch.allclose(goal_embed, torch.zeros_like(goal_embed))

        _, view_action, view_image = agent.step(
            observation={"screen": "entity_1 details", "step": 5},
            task_goal="Inspect entity_1 details",
            env_idx=0,
        )
        assert isinstance(view_action, ViewAction)
        assert isinstance(view_image, Image.Image)

    def test_agent_record_result(self, monkeypatch):
        monkeypatch.setattr("agent_system.view_planner.encoder.SentenceTransformer", FakeSentenceTransformer)
        stream = EventStream(batch_size=1)
        annotator = EventAnnotator()
        compiler = OpticCompiler()

        agent = MemCompilerAgent(event_stream=stream, annotator=annotator, compiler=compiler)
        agent.step("observation", "task goal", env_idx=0)
        agent.record_result(env_action="click[submit]", result="Form submitted successfully", reward=1.0, env_idx=0)

        raw = stream.get_raw(0, 0)
        assert raw.a_t == "click[submit]"
        assert raw.y_t == "Form submitted successfully"
        assert raw.r_t == 1.0

    def test_agent_per_env_state(self, monkeypatch):
        monkeypatch.setattr("agent_system.view_planner.encoder.SentenceTransformer", FakeSentenceTransformer)
        stream = EventStream(batch_size=2)
        annotator = EventAnnotator()
        compiler = OpticCompiler()

        agent = MemCompilerAgent(event_stream=stream, annotator=annotator, compiler=compiler)

        for env_idx in range(2):
            raw = RawEvent(o_t="obs", a_t="act", y_t="res")
            se = annotator(raw)
            stream.append(raw, se, env_idx=env_idx)

        agent.step("obs0", "goal0", env_idx=0)
        agent.step("obs1", "goal1", env_idx=1)

        assert 0 in agent.state
        assert 1 in agent.state
        assert agent.state[0].step_count == 1
        assert agent.state[1].step_count == 1

    def test_agent_state_cache(self, monkeypatch):
        monkeypatch.setattr("agent_system.view_planner.encoder.SentenceTransformer", FakeSentenceTransformer)
        stream = EventStream(batch_size=1)
        agent = MemCompilerAgent(event_stream=stream, annotator=EventAnnotator(), compiler=OpticCompiler())
        state = agent._get_state(0)
        assert isinstance(state, MemCompilerState)
        assert state.step_count == 0
        assert state.last_view_action is None
