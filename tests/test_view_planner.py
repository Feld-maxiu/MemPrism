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

"""Tests for view_planner: encoder, planner, training components."""

from pathlib import Path

import pytest
import torch

from agent_system.view_planner.encoder import (
    DEFAULT_MINILM_MODEL_NAME,
    GLOBAL_STATS_KEYS,
    EventWindowSummarizer,
    MiniLMTextEncoder,
    PositionalEncoding,
    ViewEncoder,
    extract_global_stats,
)
from agent_system.view_planner.planner import ViewPlanner
from agent_system.view_planner.training.offline_labeler import (
    OfflineLabeler,
    UtilityWeights,
    _compute_short_rollout_return,
    _compute_step_correct,
    compute_view_cost,
    estimate_utility,
    generate_candidates,
    label_best_candidate,
    label_preference_pair,
)
from agent_system.view_planner.training.bc_trainer import (
    BCTrainer,
    SoftDistillationDataset,
    SoftDistillationTrainer,
    ViewPlanningDataset,
    lightweight_structural_action_costs,
)
from agent_system.view_planner.training.candidate_verification import (
    CandidateScore,
    build_candidate_views,
    construct_dpo_pairs,
    score_candidates,
)
from agent_system.view_planner.training.joint_trainer import (
    DPOPairDataset,
    DPOTrainer,
    JointTrainer,
    PreferenceDataset,
)
from agent_system.view_planner.training.reference_actions import (
    action_match_score,
    canonicalize_action,
)
from agent_system.view_planner.training.teacher import (
    build_action_conditioned_view_teacher_prompt,
    normalize_teacher_distribution,
    teacher_distribution_to_dense,
)

from agent_system.view_compiler.view_types import (
    ALL_VIEW_ACTIONS,
    CandidateConfig,
    EntityFilter,
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewScope,
    ViewType,
    get_action_space_description,
    view_action_from_dict,
    view_action_to_dict,
)

from agent_system.event_stream.events import (
    OutcomeType,
    RawEvent,
    StateDiff,
    StructuredEvent,
)
from agent_system.event_stream.event_stream import EventStream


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
                values = [(ord(ch) % 31) / 31.0 for ch in text[: min(len(text), self._dim)]]
                vec[: len(values)] = torch.tensor(values, dtype=torch.float32)
                if normalize_embeddings and torch.count_nonzero(vec).item() > 0:
                    vec = torch.nn.functional.normalize(vec, dim=0)
            rows.append(vec)
        return torch.stack(rows, dim=0)


@pytest.fixture
def populated_stream():
    stream = EventStream(batch_size=1)
    for i in range(10):
        raw = RawEvent(
            o_t=f"obs_{i}",
            a_t=f"act_{i}",
            y_t=f"result_{i}",
            r_t=1.0 if i % 3 == 0 else 0.0,
        )
        se = StructuredEvent(
            time=float(i),
            entity=f"entity_{i % 3}",
            act_type="click" if i % 2 == 0 else "input",
            outcome_type=OutcomeType.STATE_UPDATE if i % 3 != 0 else OutcomeType.EXCEPTION,
            delta_s=[StateDiff(key=f"k{i}", new_value=f"v{i}")] if i % 2 == 0 else [],
        )
        stream.append(raw, se, env_idx=0)
    return stream


class TestEncoder:
    def test_positional_encoding(self):
        pe = PositionalEncoding(d_model=256, max_len=10)
        x = torch.randn(2, 4, 256)
        out = pe(x)
        assert out.shape == (2, 4, 256)

    def test_minilm_text_encoder_same_input_same_output(self, monkeypatch):
        monkeypatch.setattr("agent_system.view_planner.encoder.SentenceTransformer", FakeSentenceTransformer)
        monkeypatch.setenv("MEMCOMPILER_TEXT_ENCODER_BACKEND", "sentence_transformers")
        encoder = MiniLMTextEncoder(model_name=DEFAULT_MINILM_MODEL_NAME)
        x1 = encoder.encode("Open the settings panel")
        x2 = encoder.encode("Open the settings panel")
        assert x1.shape == (384,)
        assert torch.allclose(x1, x2)

    def test_minilm_text_encoder_non_string_input(self, monkeypatch):
        monkeypatch.setattr("agent_system.view_planner.encoder.SentenceTransformer", FakeSentenceTransformer)
        monkeypatch.setenv("MEMCOMPILER_TEXT_ENCODER_BACKEND", "sentence_transformers")
        encoder = MiniLMTextEncoder(model_name=DEFAULT_MINILM_MODEL_NAME)
        value = {"page": "settings", "step": 3}
        vec = encoder.encode(value)
        assert vec.shape == (384,)
        assert vec.dtype == torch.float32

    def test_minilm_text_encoder_prefers_direct_local_repo_folder(self, monkeypatch):
        monkeypatch.setattr("agent_system.view_planner.encoder.SentenceTransformer", FakeSentenceTransformer)
        monkeypatch.setenv("MEMCOMPILER_TEXT_ENCODER_BACKEND", "sentence_transformers")
        base_dir = Path("logs") / "test_minilm_local_repo"
        local_model = base_dir / "sentence-transformers" / "all-MiniLM-L6-v2"
        local_model.mkdir(parents=True, exist_ok=True)
        try:
            (local_model / "config.json").write_text("{}", encoding="utf-8")
            encoder = MiniLMTextEncoder(
                model_name=DEFAULT_MINILM_MODEL_NAME,
                cache_folder=str(base_dir),
            )
            assert Path(encoder.model.model_name).resolve() == local_model.resolve()
        finally:
            config_path = local_model / "config.json"
            if config_path.exists():
                config_path.unlink()
            for path in [local_model, local_model.parent, local_model.parent.parent]:
                if path.exists():
                    path.rmdir()

    def test_view_encoder_forward(self):
        encoder = ViewEncoder(d_model=256, n_heads=4, n_layers=2)
        B = 2
        obs = torch.randn(B, 384)
        goal = torch.randn(B, 384)
        window = torch.randn(B, 128)
        stats = torch.randn(B, len(GLOBAL_STATS_KEYS))
        z = encoder(obs, goal, window, stats)
        assert z.shape == (B, 256)

    def test_view_encoder_batch_1(self):
        encoder = ViewEncoder(d_model=256, n_heads=4, n_layers=2)
        obs = torch.randn(1, 384)
        goal = torch.randn(1, 384)
        window = torch.randn(1, 128)
        stats = torch.randn(1, len(GLOBAL_STATS_KEYS))
        z = encoder(obs, goal, window, stats)
        assert z.shape == (1, 256)

    def test_extract_global_stats_empty(self):
        stream = EventStream(batch_size=1)
        stats = extract_global_stats(stream, env_idx=0)
        assert set(stats.keys()) == set(GLOBAL_STATS_KEYS)
        assert stats["failure_ratio"] == 0.0
        assert stats["total_steps_norm"] == 0.0

    def test_extract_global_stats(self, populated_stream):
        stats = extract_global_stats(populated_stream, env_idx=0)
        assert set(stats.keys()) == set(GLOBAL_STATS_KEYS)
        assert 0.0 <= stats["failure_ratio"] <= 1.0
        assert 0.0 <= stats["recent_entity_hash"] <= 1.0 or -1.0 <= stats["recent_entity_hash"] <= 1.0

    def test_extract_global_stats_counts_state_update_outcome_without_delta(self):
        stream = EventStream(batch_size=1)
        raw = RawEvent(
            o_t="before",
            a_t="click continue",
            y_t="after",
            m_t={"dataset": "mind2web"},
        )
        structured = StructuredEvent(
            time=0.0,
            entity="continue",
            act_type="click",
            outcome_type=OutcomeType.STATE_UPDATE,
            delta_s=[],
        )
        stream.append(raw, structured, env_idx=0)

        stats = extract_global_stats(stream, env_idx=0)

        assert stats["state_change_ratio"] == 1.0
        assert stats["recent_state_update_density"] == 1.0

    def test_extract_global_stats_is_deterministic(self, populated_stream):
        stats_1 = extract_global_stats(populated_stream, env_idx=0)
        stats_2 = extract_global_stats(populated_stream, env_idx=0)
        assert stats_1 == stats_2

    def test_event_window_summarizer(self, populated_stream):
        summarizer = EventWindowSummarizer(window_size=8, output_dim=128)
        summary = summarizer.summarize(populated_stream, env_idx=0)
        assert summary.shape == (128,)
        assert summary.dtype == torch.float32
        assert torch.count_nonzero(summary).item() > 0

    def test_event_window_summarizer_uses_top_action_frequency_signature(self):
        stream = EventStream(batch_size=1)
        actions = [
            "look",
            "look",
            "open drawer 1",
            "look",
            "inventory",
            "open drawer 1",
            "inventory",
            "look",
        ]
        for idx, action in enumerate(actions):
            raw = RawEvent(
                o_t=f"obs_{idx}",
                a_t=action,
                y_t=f"result_{idx}",
                r_t=0.0,
            )
            # Use a flat act_type to show the signature comes from raw actions,
            # not the coarse structured category.
            se = StructuredEvent(
                time=float(idx),
                entity=f"entity_{idx % 2}",
                act_type="other",
                outcome_type=OutcomeType.NO_OBSERVED_CHANGE,
                delta_s=[],
            )
            stream.append(raw, se, env_idx=0)

        summarizer = EventWindowSummarizer(window_size=8, output_dim=128, channel="action_frequency")
        summary = summarizer.summarize(stream, env_idx=0)

        expected = torch.tensor([0.5, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        assert torch.allclose(summary[:8], expected)

    def test_event_window_summarizer_action_frequency_uses_action_op_when_available(self):
        stream = EventStream(batch_size=1)
        actions = [
            '{"op":"CLICK","ref":"e1"}',
            '{"action_type":"click","target":"submit"}',
            '{"type":"TYPE","value":"Boston"}',
            "CLICK: Submit",
        ]
        for idx, action in enumerate(actions):
            raw = RawEvent(
                o_t=f"obs_{idx}",
                a_t=action,
                y_t=f"result_{idx}",
                r_t=0.0,
            )
            se = StructuredEvent(
                time=float(idx),
                entity=f"entity_{idx}",
                act_type="other",
                outcome_type=OutcomeType.NO_OBSERVED_CHANGE,
                delta_s=[],
            )
            stream.append(raw, se, env_idx=0)

        summarizer = EventWindowSummarizer(window_size=8, output_dim=128, channel="action_frequency")
        summary = summarizer.summarize(stream, env_idx=0)

        expected = torch.tensor([0.75, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        assert torch.allclose(summary[:8], expected)

    def test_event_window_summarizer_legacy_channel_uses_structured_action_types(self):
        stream = EventStream(batch_size=1)
        for idx, action in enumerate(["look", "open drawer 1", "inventory", "look"]):
            raw = RawEvent(
                o_t=f"obs_{idx}",
                a_t=action,
                y_t=f"result_{idx}",
                r_t=0.0,
            )
            se = StructuredEvent(
                time=float(idx),
                entity=f"entity_{idx % 2}",
                act_type="click" if idx % 2 == 0 else "input",
                outcome_type=OutcomeType.NO_OBSERVED_CHANGE,
                delta_s=[],
            )
            stream.append(raw, se, env_idx=0)

        summarizer = EventWindowSummarizer(window_size=8, output_dim=128, channel="legacy")
        summary = summarizer.summarize(stream, env_idx=0)

        expected = torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        assert torch.allclose(summary[:8], expected)
        assert torch.allclose(summary[8:11], torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32))
        assert summary[19].item() == pytest.approx(2.0 / 3.0)
        assert summary[26].item() == pytest.approx(1.0 / 3.0)

    def test_event_window_summarizer_empty(self):
        stream = EventStream(batch_size=1)
        summarizer = EventWindowSummarizer(window_size=8, output_dim=128)
        summary = summarizer.summarize(stream, env_idx=0)
        assert summary.shape == (128,)


class TestPlanner:
    def test_planner_forward_returns_joint_logits(self):
        planner = ViewPlanner(d_model=256)
        z = torch.randn(4, 256)
        joint_logits = planner(z)
        assert joint_logits.shape == (4, 144)

    def test_planner_forward_diagnostics(self):
        planner = ViewPlanner(d_model=256)
        z = torch.randn(4, 256)
        logits_tau, logits_sigma, logits_gamma, entity_hint = planner.forward_diagnostics(z)
        assert logits_tau.shape == (4, 4)
        assert logits_sigma.shape == (4, 12)
        assert logits_gamma.shape == (4, 3)
        assert entity_hint.shape == (4, planner.entity_hint_dim)

    def test_planner_predict_greedy(self):
        planner = ViewPlanner(d_model=256)
        z = torch.randn(1, 256)
        action = planner.predict(z, greedy=True)
        assert isinstance(action, ViewAction)
        assert isinstance(action.view_type, ViewType)
        assert isinstance(action.scope, ViewScope)
        assert isinstance(action.granularity, Granularity)

    def test_planner_predict_sample(self):
        planner = ViewPlanner(d_model=256)
        z = torch.randn(1, 256)
        action = planner.predict(z, greedy=False)
        assert isinstance(action, ViewAction)

    def test_planner_predict_from_1d(self):
        planner = ViewPlanner(d_model=256)
        z = torch.randn(256)
        action = planner.predict(z, greedy=True)
        assert isinstance(action, ViewAction)

    def test_planner_predict_batch(self):
        planner = ViewPlanner(d_model=256)
        z = torch.randn(4, 256)
        actions = planner.predict_batch(z, greedy=True)
        assert len(actions) == 4
        assert all(isinstance(a, ViewAction) for a in actions)

    def test_planner_joint_logits_and_topk(self):
        planner = ViewPlanner(d_model=256)
        z = torch.randn(2, 256)
        logits = planner.forward_joint_logits(z)
        assert logits.shape == (2, 144)
        top = planner.top_k_actions(z[:1], k=3)
        assert len(top) == 3
        assert all(isinstance(a, ViewAction) for a in top)


class TestNewTrainingFlowHelpers:
    def test_canonical_action_space_json(self):
        space = get_action_space_description()
        assert space["num_actions"] == 144
        action = view_action_from_dict({
            "tau": "ActionEffect",
            "window": "recent_short",
            "filter": "exception",
            "gamma": "medium",
        })
        assert view_action_to_dict(action) == {
            "tau": "ActionEffect",
            "window": "recent_short",
            "filter": "exception",
            "gamma": "medium",
        }

    def test_reference_action_matching(self):
        ref = {"action_type": "click", "target": "Submit", "value": None}
        assert canonicalize_action("click[submit]") == {
            "action_type": "click",
            "target": "submit",
            "value": None,
        }
        assert action_match_score("click[submit]", ref) == 1.0
        assert action_match_score("click[cancel]", ref) == 0.25

    def test_teacher_distribution_to_dense(self):
        raw = {
            "teacher_distribution": [
                {
                    "a_view": {
                        "tau": "ActionEffect",
                        "window": "recent_short",
                        "filter": "exception",
                        "gamma": "medium",
                    },
                    "score": 2.0,
                    "rationale": "recent exception matters",
                },
                {
                    "a_view": {
                        "tau": "TemporalTrace",
                        "window": "recent_short",
                        "filter": "all",
                        "gamma": "coarse",
                    },
                    "score": 1.0,
                },
            ]
        }
        dist = normalize_teacher_distribution(raw)
        dense = teacher_distribution_to_dense(dist)
        assert len(dist) == 2
        assert abs(sum(x.score for x in dist) - 1.0) < 1e-6
        assert len(dense) == 144
        assert abs(sum(dense) - 1.0) < 1e-6

    def test_dependency_chain_teacher_prompt_matches_current_anchor_semantics(self):
        prompt = build_action_conditioned_view_teacher_prompt(
            observation="mug is now in cabinet 2",
            goal="put mug 1 in cabinet 2",
            event_stream="step 1 take mug; step 2 put mug in cabinet",
            reference_next_action={"action": "look"},
            top_k=3,
        )

        assert "goal completion or the reference next action" in prompt
        assert "current/latest event as anchor" in prompt
        assert "immediate previous event first" in prompt
        assert "coarse: up to 6 chain events" in prompt
        assert "medium: up to 8 chain events" in prompt
        assert "fine: up to 10 chain events" in prompt
        assert "window/filter only affect extra historical candidates" in prompt
        assert "latest exception, latest no_observed_change" not in prompt


class TestOfflineLabeler:
    def test_generate_candidates(self, populated_stream):
        candidates = generate_candidates(populated_stream, env_idx=0)
        assert len(candidates) == 32
        assert any(c.scope.outcome_filter == OutcomeFilter.STATE_UPDATE for c in candidates)
        assert all(c.scope.entity_filter == EntityFilter.NONE for c in candidates)

    def test_generate_candidates_entity_hint_not_filter_axis(self, populated_stream):
        candidates = generate_candidates(populated_stream, env_idx=0, active_entity="entity_1")
        assert all(c.scope.entity_filter == EntityFilter.NONE for c in candidates)
        assert any(c.scope.active_entity == "entity_1" for c in candidates)

    def test_generate_candidates_custom_k(self, populated_stream):
        cfg = CandidateConfig(k=8)
        candidates = generate_candidates(populated_stream, env_idx=0, config=cfg)
        assert len(candidates) == 8

    def test_no_duplicate_candidates(self, populated_stream):
        candidates = generate_candidates(populated_stream, env_idx=0)
        assert len(set(candidates)) == len(candidates)

    def test_compute_view_cost(self, populated_stream):
        va = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.COARSE)
        cost = compute_view_cost(va, populated_stream)
        assert cost > 0

    def test_cost_increases_with_granularity(self, populated_stream):
        va_coarse = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.COARSE)
        va_fine = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.FINE)
        assert compute_view_cost(va_fine, populated_stream) > compute_view_cost(va_coarse, populated_stream)

    def test_estimate_utility(self, populated_stream):
        va = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.MEDIUM)
        u = estimate_utility(va, populated_stream, env_idx=0, step_idx=0)
        assert isinstance(u, float)

    def test_label_best_candidate(self, populated_stream):
        candidates = generate_candidates(populated_stream, env_idx=0)
        best, utility, utilities = label_best_candidate(
            candidates, populated_stream, env_idx=0, step_idx=0, oracle_actions=["act_0"] * 10,
        )
        assert isinstance(best, ViewAction)
        assert len(utilities) == len(candidates)

    def test_label_preference_pair_uses_extremes(self, populated_stream):
        candidates = generate_candidates(populated_stream, env_idx=0)
        preferred, dispreferred, utilities = label_preference_pair(
            candidates, populated_stream, env_idx=0, step_idx=0, oracle_actions=["act_0"] * 10,
        )
        ranked = sorted(range(len(utilities)), key=lambda i: (utilities[i], -i))
        assert preferred == candidates[ranked[-1]]
        assert dispreferred == candidates[ranked[0]]

    def test_estimate_utility_with_compiler(self, populated_stream):
        from agent_system.view_compiler.compiler import OpticCompiler

        compiler = OpticCompiler()
        va = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.MEDIUM)
        u = estimate_utility(va, populated_stream, env_idx=0, step_idx=0, compiler=compiler)
        assert isinstance(u, float)

    def test_compute_view_cost_with_compiler(self, populated_stream):
        from agent_system.view_compiler.compiler import OpticCompiler

        compiler = OpticCompiler()
        va = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.COARSE)
        cost = compute_view_cost(va, populated_stream, compiler=compiler)
        assert cost > 0

    def test_candidates_differ_in_utility(self, populated_stream):
        candidates = generate_candidates(populated_stream, env_idx=0)
        _, _, utilities = label_best_candidate(
            candidates, populated_stream, env_idx=0, step_idx=0, oracle_actions=["act_0"] * 10,
        )
        unique_utilities = len(set(round(u, 6) for u in utilities))
        assert unique_utilities > 1

    def test_generate_candidates_reproducible(self, populated_stream):
        c1 = generate_candidates(populated_stream, env_idx=0, seed=42)
        c2 = generate_candidates(populated_stream, env_idx=0, seed=42)
        assert c1 == c2

    def test_generate_candidates_reproducible_different_seed(self, populated_stream):
        cfg = CandidateConfig(k=40)
        c1 = generate_candidates(populated_stream, env_idx=0, config=cfg, seed=42)
        c2 = generate_candidates(populated_stream, env_idx=0, config=cfg, seed=99)
        assert c1 != c2

    def test_labeler_encode_decode(self):
        labeler = OfflineLabeler()
        va = ViewAction(
            view_type=ViewType.DEPENDENCY_CHAIN,
            scope=ViewScope(TimeWindow.K2, EntityFilter.ACTIVE, OutcomeFilter.EXCEPTION),
            granularity=Granularity.FINE,
        )
        tau, sigma, gamma = labeler.encode_label(va)
        assert isinstance(tau, int)
        assert isinstance(sigma, int)
        assert isinstance(gamma, int)

    def test_step_correct_with_policy_fn(self, populated_stream):
        from agent_system.view_compiler.compiler import OpticCompiler

        compiler = OpticCompiler()
        va = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.ALL), Granularity.MEDIUM)
        oracle_actions = [f"act_{i}" for i in range(10)]

        def mock_policy(view_image, observation):
            idx = int(observation.split("_")[1])
            return oracle_actions[idx]

        sc = _compute_step_correct(
            populated_stream, va, env_idx=0, step_idx=0, oracle_actions=oracle_actions, compiler=compiler, policy_fn=mock_policy,
        )
        assert sc == 1.0

    def test_step_correct_mismatch(self, populated_stream):
        from agent_system.view_compiler.compiler import OpticCompiler

        compiler = OpticCompiler()
        va = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.ALL), Granularity.MEDIUM)
        oracle_actions = ["act_0", "act_1", "act_2"]

        def bad_policy(view_image, observation):
            return "wrong_action"

        sc = _compute_step_correct(
            populated_stream, va, env_idx=0, step_idx=0, oracle_actions=oracle_actions, compiler=compiler, policy_fn=bad_policy,
        )
        assert sc == 0.0

    def test_step_correct_fallback_no_policy(self, populated_stream):
        va = ViewAction(ViewType.ACTION_EFFECT, ViewScope(TimeWindow.ALL), Granularity.MEDIUM)
        sc = _compute_step_correct(
            populated_stream, va, env_idx=0, step_idx=0, oracle_actions=[], compiler=None, policy_fn=None,
        )
        assert 0.0 < sc <= 1.0

    def test_short_rollout_return(self, populated_stream):
        ret = _compute_short_rollout_return(populated_stream, env_idx=0, step_idx=0, n_steps=10)
        assert abs(ret - 0.4) < 1e-6

    def test_short_rollout_return_partial(self, populated_stream):
        ret = _compute_short_rollout_return(populated_stream, env_idx=0, step_idx=8, n_steps=10)
        assert abs(ret - 0.5) < 1e-6

    def test_short_rollout_return_out_of_range(self, populated_stream):
        ret = _compute_short_rollout_return(populated_stream, env_idx=0, step_idx=100, n_steps=10)
        assert ret == 0.0

    def test_labeler_with_oracle_actions(self, populated_stream):
        labeler = OfflineLabeler()
        oracle_actions = [f"act_{i}" for i in range(10)]
        best, candidates, utility = labeler.label_step(populated_stream, env_idx=0, step_idx=2, oracle_actions=oracle_actions)
        assert isinstance(best, ViewAction)
        assert len(candidates) == 32
        assert isinstance(utility, float)

    def test_labeler_with_policy_fn(self, populated_stream):
        from agent_system.view_compiler.compiler import OpticCompiler

        compiler = OpticCompiler()
        oracle_actions = [f"act_{i}" for i in range(10)]

        def mock_policy(view_image, observation):
            idx = int(observation.split("_")[1])
            return oracle_actions[idx]

        labeler = OfflineLabeler(compiler=compiler, policy_fn=mock_policy)
        best, candidates, utility = labeler.label_step(populated_stream, env_idx=0, step_idx=0, oracle_actions=oracle_actions)
        assert isinstance(best, ViewAction)
        assert len(candidates) == 32


class TestCandidateVerification:
    def test_build_candidate_views_k12(self, populated_stream):
        planner = ViewPlanner(d_model=256)
        z = torch.randn(1, 256)
        teacher = normalize_teacher_distribution({
            "teacher_distribution": [
                {
                    "a_view": {
                        "tau": "ActionEffect",
                        "window": "recent_short",
                        "filter": "exception",
                        "gamma": "medium",
                    },
                    "score": 1.0,
                }
            ]
        })
        candidates = build_candidate_views(z, teacher, planner, K=12, seed=7)
        assert len(candidates) == 12
        assert len({c.a_view.action_index for c in candidates}) == 12
        assert candidates[0].source == "teacher"
        assert any(c.source.startswith("random") for c in candidates)

    def test_score_candidates_single_step(self, populated_stream):
        from agent_system.view_compiler.compiler import OpticCompiler

        class CountingCompiler(OpticCompiler):
            def __init__(self):
                super().__init__()
                self.estimate_calls = 0

            def estimate_tokens(self, *args, **kwargs):
                self.estimate_calls += 1
                return super().estimate_tokens(*args, **kwargs)

        compiler = CountingCompiler()
        candidates = [
            ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.COARSE),
            ViewAction(ViewType.ACTION_EFFECT, ViewScope(TimeWindow.K1, outcome_filter=OutcomeFilter.EXCEPTION), Granularity.MEDIUM),
        ]
        reference_next_action = {
            "action_type": "click",
            "target": "button",
            "value": None,
        }

        def frozen_target_vlm(observation, goal, view):
            return {"action_type": "click", "target": "button", "value": None}

        scored = score_candidates(
            candidates,
            compiler=compiler,
            event_stream=populated_stream,
            observation="obs_0",
            goal="goal",
            reference_next_action=reference_next_action,
            target_vlm_predict_action=frozen_target_vlm,
            n_samples=1,
        )
        assert len(scored) == 2
        assert all(s.AMR == 1.0 for s in scored)
        assert all(0.0 <= s.cost_norm <= 1.0 for s in scored)
        assert compiler.estimate_calls == len(candidates)

    def test_construct_dpo_pairs_uses_amr_first(self):
        plus = CandidateScore(
            a_view=ALL_VIEW_ACTIONS[0],
            source="planner",
            AMR=1.0,
            cost_norm=0.9,
            score=0.91,
            pred_actions=[],
        )
        hard = CandidateScore(
            a_view=ALL_VIEW_ACTIONS[1],
            source="teacher",
            AMR=0.0,
            cost_norm=0.1,
            score=0.1,
            pred_actions=[],
        )
        rand = CandidateScore(
            a_view=ALL_VIEW_ACTIONS[2],
            source="random",
            AMR=0.0,
            cost_norm=0.1,
            score=0.0,
            pred_actions=[],
        )
        pairs = construct_dpo_pairs(torch.randn(256), [plus, hard, rand], margin=0.25)
        assert {p["pair_type"] for p in pairs} == {"hard_negative", "random_negative"}
        assert pairs[0]["a_plus"] == view_action_to_dict(plus.a_view)


class TestBCTrainer:
    def test_dataset(self):
        z = [torch.randn(256) for _ in range(16)]
        y_tau = [i % 4 for i in range(16)]
        y_sigma = [i % 12 for i in range(16)]
        y_gamma = [i % 3 for i in range(16)]
        ds = ViewPlanningDataset(z, y_tau, y_sigma, y_gamma)
        assert len(ds) == 16
        item = ds[0]
        assert len(item) == 4

    def test_train_step(self):
        planner = ViewPlanner(d_model=256)
        trainer = BCTrainer(planner, lr=1e-4)
        z = torch.randn(4, 256)
        y_tau = torch.tensor([0, 1, 2, 3])
        y_sigma = torch.tensor([0, 1, 2, 3])
        y_gamma = torch.tensor([0, 1, 2, 0])
        losses = trainer.train_step(z, y_tau, y_sigma, y_gamma)
        assert "loss" in losses
        assert "loss_tau" in losses
        assert "loss_sigma" in losses
        assert "loss_gamma" in losses

    def test_evaluate(self):
        planner = ViewPlanner(d_model=256)
        trainer = BCTrainer(planner, lr=1e-4)
        z = [torch.randn(256) for _ in range(8)]
        y_tau = [i % 4 for i in range(8)]
        y_sigma = [i % 12 for i in range(8)]
        y_gamma = [i % 3 for i in range(8)]
        ds = ViewPlanningDataset(z, y_tau, y_sigma, y_gamma)
        loader = torch.utils.data.DataLoader(ds, batch_size=4)
        metrics = trainer.evaluate(loader)
        assert "acc_tau" in metrics
        assert "acc_sigma" in metrics
        assert "acc_gamma" in metrics


class TestSoftDistillationTrainer:
    def test_soft_distillation_dataset(self):
        z = [torch.randn(256) for _ in range(3)]
        q = []
        for i in range(3):
            dense = torch.zeros(144)
            dense[i] = 1.0
            q.append(dense)
        costs = [torch.linspace(0, 1, 144) for _ in range(3)]
        ds = SoftDistillationDataset(z, q, action_costs=costs)
        item = ds[0]
        assert len(item) == 4
        assert item[1].shape == (144,)
        assert item[3].shape == (144,)

    def test_lightweight_structural_action_costs(self, populated_stream):
        costs = lightweight_structural_action_costs(populated_stream)
        assert costs.shape == (144,)
        assert torch.all(costs >= 0)
        assert costs.max().item() == pytest.approx(1.0)

    def test_soft_distillation_train_step(self):
        planner = ViewPlanner(d_model=256)
        trainer = SoftDistillationTrainer(planner, lr=1e-4)
        z = torch.randn(4, 256)
        q = torch.zeros(4, 144)
        q[:, 0] = 0.7
        q[:, 1] = 0.3
        action_costs = torch.linspace(0, 1, 144).unsqueeze(0).repeat(4, 1)
        metrics = trainer.train_step(z, q, action_costs=action_costs)
        assert "distillation_kl" in metrics
        assert "expected_cost" in metrics
        assert metrics["expected_cost"] > 0.0
        assert "view_type_accuracy" in metrics
        ref = trainer.make_reference_planner()
        assert all(not p.requires_grad for p in ref.parameters())


class TestJointTrainer:
    def test_preference_dataset_from_ranked_candidates(self):
        z = [torch.randn(256)]
        low = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.COARSE)
        high = ViewAction(ViewType.ENTITY_STATE, ViewScope(TimeWindow.ALL, outcome_filter=OutcomeFilter.STATE_UPDATE), Granularity.FINE)
        ds = PreferenceDataset.from_ranked_candidates(z, [[low, high]], [[-1.0, 2.0]])
        item = ds[0]
        assert item[1] == 2
        assert item[4] == 0

    def test_dpo_loss(self):
        planner = ViewPlanner(d_model=256)
        ref = ViewPlanner(d_model=256)
        ref.load_state_dict(planner.state_dict())
        trainer = JointTrainer(planner, ref, lr=1e-4)

        z = torch.randn(4, 256)
        pref_tau = torch.tensor([0, 1, 2, 3])
        pref_sigma = torch.tensor([0, 1, 2, 3])
        pref_gamma = torch.tensor([0, 1, 2, 0])
        dispr_tau = torch.tensor([3, 2, 1, 0])
        dispr_sigma = torch.tensor([11, 5, 10, 3])
        dispr_gamma = torch.tensor([2, 1, 0, 2])

        loss, metrics = trainer.dpo_loss(z, pref_tau, pref_sigma, pref_gamma, dispr_tau, dispr_sigma, dispr_gamma)
        assert isinstance(loss, torch.Tensor)
        assert "dpo_loss" in metrics
        assert "bc_loss" in metrics

    def test_train_step(self):
        planner = ViewPlanner(d_model=256)
        ref = ViewPlanner(d_model=256)
        ref.load_state_dict(planner.state_dict())
        trainer = JointTrainer(planner, ref, lr=1e-4)

        z = torch.randn(4, 256)
        metrics = trainer.train_step(
            z,
            torch.tensor([0, 1, 2, 3]),
            torch.tensor([0, 1, 2, 3]),
            torch.tensor([0, 1, 2, 0]),
            torch.tensor([3, 2, 1, 0]),
            torch.tensor([11, 5, 10, 3]),
            torch.tensor([2, 1, 0, 2]),
        )
        assert "dpo_loss" in metrics
        assert "logp_pref_mean" in metrics
        assert "logp_dispr_mean" in metrics

    def test_joint_dpo_trainer(self):
        planner = ViewPlanner(d_model=256)
        ref = ViewPlanner(d_model=256)
        ref.load_state_dict(planner.state_dict())
        trainer = DPOTrainer(planner, ref, lr=1e-4)
        z = torch.randn(4, 256)
        metrics = trainer.train_step(z, torch.tensor([0, 1, 2, 3]), torch.tensor([4, 5, 6, 7]))
        assert "dpo_loss" in metrics
        assert "kl_to_ref" in metrics

    def test_dpo_pair_dataset_from_records(self):
        z = torch.randn(256)
        records = [{
            "z_t": z,
            "a_plus": view_action_to_dict(ALL_VIEW_ACTIONS[0]),
            "a_minus": view_action_to_dict(ALL_VIEW_ACTIONS[1]),
            "pair_type": "hard_negative",
            "metadata": {"AMR_plus": 1.0, "AMR_minus": 0.0},
        }]
        ds = DPOPairDataset.from_pair_records(records)
        assert len(ds) == 1
        assert ds[0][1] == 0
        assert ds[0][2] == 1
