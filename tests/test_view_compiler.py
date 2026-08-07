"""V3 tests for view types, extractors, renderers, and compiler."""

from PIL import Image
import pytest

from agent_system.event_stream.annotator import EventAnnotator
from agent_system.event_stream.event_stream import EventStream
from agent_system.event_stream.events import OutcomeType, RawEvent, StateDiff, StructuredEvent
from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_compiler.extractors import (
    ActionEffectExtractor,
    DependencyChainExtractor,
    EntityStateExtractor,
    TemporalTraceExtractor,
)
from agent_system.view_compiler.extractors.base import IntermediateStruct
from agent_system.view_compiler.renderers import (
    ActionEffectRenderer,
    DependencyChainRenderer,
    EntityStateRenderer,
    TemporalTraceRenderer,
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
    decode_granularity,
    decode_scope,
    decode_view_type,
    encode_granularity,
    encode_scope,
    encode_view_type,
    get_action_by_index,
    get_action_space_description,
    get_action_space_size,
    get_num_granularities,
    get_num_scope_classes,
    get_num_view_types,
    get_view_type_actions,
    view_action_from_dict,
    view_action_to_dict,
)


@pytest.fixture
def sample_events():
    return [
        StructuredEvent(
            time=1.0,
            entity="drawer 1",
            act_type="modify",
            outcome_type=OutcomeType.STATE_UPDATE,
            delta_s=[StateDiff(key="drawer 1:state", old_value="closed", new_value="open")],
            tags=["outcome:state_update", "state_mutation"],
        ),
        StructuredEvent(
            time=2.0,
            entity="drawer 1",
            act_type="retrieve",
            outcome_type=OutcomeType.STATE_UPDATE,
            delta_s=[StateDiff(key="held_object", old_value=None, new_value="cd 1")],
            tags=["outcome:state_update", "success", "state_mutation"],
        ),
        StructuredEvent(
            time=3.0,
            entity="cabinet 2",
            act_type="click",
            outcome_type=OutcomeType.NO_OBSERVED_CHANGE,
            delta_s=[],
            tags=["outcome:no_observed_change"],
        ),
        StructuredEvent(
            time=4.0,
            entity="cabinet 2",
            act_type="click",
            outcome_type=OutcomeType.EXCEPTION,
            delta_s=[],
            tags=["outcome:exception", "needs_attention"],
        ),
    ]


@pytest.fixture
def event_stream_with_data(sample_events):
    stream = EventStream(batch_size=1)
    for idx, structured in enumerate(sample_events):
        raw = RawEvent(o_t=f"obs {idx}", a_t=f"act {idx}", y_t=f"result {idx}", m_t={"timestamp": idx})
        stream.append(raw, structured, env_idx=0)
    return stream


def _dependency_event(
    step,
    entity="mug 1",
    outcome=OutcomeType.STATE_UPDATE,
    deltas=None,
    tags=None,
    action_label=None,
):
    ev = StructuredEvent(
        time=float(step),
        entity=entity,
        act_type="interact",
        outcome_type=outcome,
        delta_s=deltas or [],
        tags=tags or [],
    )
    ev.step_idx = step
    ev.action_label = action_label or f"act step {step}"
    ev.raw_action = ev.action_label
    return ev


class TestViewTypesV3:
    def test_enum_values(self):
        assert list(ViewType) == [
            ViewType.TEMPORAL_TRACE,
            ViewType.ACTION_EFFECT,
            ViewType.ENTITY_STATE,
            ViewType.DEPENDENCY_CHAIN,
        ]
        assert list(OutcomeFilter) == [
            OutcomeFilter.ALL,
            OutcomeFilter.EXCEPTION,
            OutcomeFilter.STATE_UPDATE,
            OutcomeFilter.NO_OBSERVED_CHANGE,
        ]
        assert len(TimeWindow) == 3
        assert len(Granularity) == 3

    def test_action_space_size(self):
        assert get_action_space_size() == 144
        assert len(ALL_VIEW_ACTIONS) == 144
        assert get_num_view_types() == 4
        assert get_num_scope_classes() == 12
        assert get_num_granularities() == 3

    def test_get_action_by_index(self):
        assert isinstance(get_action_by_index(0), ViewAction)
        assert isinstance(get_action_by_index(143), ViewAction)
        with pytest.raises(IndexError):
            get_action_by_index(144)

    def test_get_view_type_actions(self):
        actions = get_view_type_actions(ViewType.ACTION_EFFECT)
        assert len(actions) == 36
        assert all(a.view_type == ViewType.ACTION_EFFECT for a in actions)

    def test_scope_to_filter(self):
        exception_scope = ViewScope(TimeWindow.K2, EntityFilter.NONE, OutcomeFilter.EXCEPTION)
        exception_filter = exception_scope.to_scope_filter()
        assert exception_filter.time_window == 10
        assert exception_filter.outcome_types == {OutcomeType.EXCEPTION}

        state_scope = ViewScope(TimeWindow.ALL, EntityFilter.NONE, OutcomeFilter.STATE_UPDATE)
        state_filter = state_scope.to_scope_filter()
        assert state_filter.time_window is None
        assert state_filter.outcome_types == {OutcomeType.STATE_UPDATE}

        no_change_scope = ViewScope(TimeWindow.ALL, EntityFilter.NONE, OutcomeFilter.NO_OBSERVED_CHANGE)
        no_change_filter = no_change_scope.to_scope_filter()
        assert no_change_filter.outcome_types == {OutcomeType.NO_OBSERVED_CHANGE}

    def test_encode_decode_axes(self):
        for vt in ViewType:
            assert decode_view_type(encode_view_type(vt)) == vt
        for gr in Granularity:
            assert decode_granularity(encode_granularity(gr)) == gr

        scope = ViewScope(TimeWindow.K2, EntityFilter.ACTIVE, OutcomeFilter.EXCEPTION)
        decoded = decode_scope(encode_scope(scope))
        assert decoded.time_window == TimeWindow.K2
        assert decoded.entity_filter == EntityFilter.NONE
        assert decoded.outcome_filter == OutcomeFilter.EXCEPTION

    def test_canonical_action_space_json_and_legacy_read_aliases(self):
        space = get_action_space_description()
        assert space["num_actions"] == 144
        assert space["tau"] == ["TemporalTrace", "ActionEffect", "EntityState", "DependencyChain"]
        assert space["sigma"]["filter"] == ["all", "exception", "state_update", "no_observed_change"]

        action = view_action_from_dict({
            "tau": "ActionOutcome",
            "window": "recent_short",
            "filter": "failure",
            "gamma": "medium",
        })
        assert action.view_type == ViewType.ACTION_EFFECT
        assert action.scope.outcome_filter == OutcomeFilter.EXCEPTION
        assert view_action_to_dict(action) == {
            "tau": "ActionEffect",
            "window": "recent_short",
            "filter": "exception",
            "gamma": "medium",
        }

    def test_candidate_config(self):
        cfg = CandidateConfig()
        assert cfg.k == 32
        assert cfg.n_view_types == 4
        assert cfg.n_outcome_filters == 4


class TestExtractorsV3:
    def test_temporal_trace_extract(self, sample_events):
        result = TemporalTraceExtractor().extract(sample_events, Granularity.FINE)
        assert isinstance(result, IntermediateStruct)
        assert result.view_type == "temporal_trace"
        assert len(result.entries) == len(sample_events)
        assert {"step", "entity", "act_type", "outcome_type", "delta_keys"}.issubset(result.entries[0])

    def test_temporal_trace_keeps_empty_mind2web_steps_as_state_update(self):
        alfworld_event = StructuredEvent(
            time=0.0,
            entity="drawer",
            act_type="click",
            outcome_type=OutcomeType.STATE_UPDATE,
            delta_s=[],
            tags=[],
        )
        mind2web_event = StructuredEvent(
            time=1.0,
            entity="search_button",
            act_type="click",
            outcome_type=OutcomeType.STATE_UPDATE,
            delta_s=[],
            tags=[],
        )
        mind2web_event.dataset = "mind2web"
        mind2web_event.interaction_delta = True

        result = TemporalTraceExtractor().extract(
            [alfworld_event, mind2web_event],
            Granularity.FINE,
        )

        assert result.entries[0]["outcome_type"] == "no_observed_change"
        assert result.entries[1]["outcome_type"] == "state_update"

    def test_temporal_trace_changes_use_key_and_new_value_only(self):
        event = StructuredEvent(
            time=0.0,
            entity="faucet",
            act_type="toggle",
            outcome_type=OutcomeType.STATE_UPDATE,
            delta_s=[
                StateDiff(
                    key="faucet.toggled",
                    old_value=False,
                    new_value=True,
                )
            ],
            tags=[],
        )

        result = TemporalTraceExtractor().extract(
            [event],
            Granularity.FINE,
        )

        assert result.entries[0]["delta_keys"] == ["toggled->True"]
        assert "faucet" not in result.entries[0]["delta_keys"][0]
        assert "False" not in result.entries[0]["delta_keys"][0]

    def test_action_effect_groups_attempts(self, sample_events):
        result = ActionEffectExtractor().extract(sample_events, Granularity.MEDIUM)
        assert result.view_type == "action_effect"
        assert result.summary["attempt_count"] == len(sample_events)
        assert any(entry["entity"] == "cabinet 2" and len(entry["attempts"]) == 2 for entry in result.entries)
        assert any(
            attempt.get("effects")
            for entry in result.entries
            for attempt in entry["attempts"]
            if attempt.get("has_delta")
        )
        assert any(
            effect.get("path") == "agent.held_object"
            for entry in result.entries
            for attempt in entry["attempts"]
            for effect in attempt.get("effects", [])
        )

    def test_entity_state_uses_new_value_only(self, sample_events):
        result = EntityStateExtractor().extract(sample_events, Granularity.FINE)
        assert result.view_type == "entity_state"
        assert result.entries
        assert all("new_value" in entry for entry in result.entries)
        assert all("old_value" not in entry for entry in result.entries)
        assert any(
            entry["entity"] == "drawer 1"
            and entry["key"] == "held_object"
            and entry["new_value"] == "cd 1"
            for entry in result.entries
        )
        assert any(
            entry["entity"] == "drawer 1"
            and entry["key"] == "state"
            and entry["new_value"] == "open"
            for entry in result.entries
        )

    def test_entity_state_tracks_entity_key_sequence_with_agent_state(self):
        events = [
            StructuredEvent(
                time=0.0,
                entity="ladle",
                act_type="pick up",
                outcome_type=OutcomeType.STATE_UPDATE,
                delta_s=[
                    StateDiff(key="held_object", new_value="ladle"),
                    StateDiff(key="ladle", new_value="be held"),
                ],
            ),
            StructuredEvent(
                time=1.0,
                entity="ladle",
                act_type="put down",
                outcome_type=OutcomeType.STATE_UPDATE,
                delta_s=[
                    StateDiff(key="held_object", new_value="none"),
                    StateDiff(key="ladle", new_value="on table"),
                ],
            ),
        ]

        result = EntityStateExtractor().extract(events, Granularity.FINE)
        entity_values = [
            entry["new_value"]
            for entry in result.entries
            if entry["entity"] == "ladle" and entry["key"] == "ladle"
        ]
        held_values = [
            entry["new_value"]
            for entry in result.entries
            if entry["entity"] == "ladle" and entry["key"] == "held_object"
        ]

        assert entity_values == ["be held", "on table"]
        assert held_values == ["ladle", "none"]

    def test_dependency_chain_has_anchor_and_previous_links(self, sample_events):
        result = DependencyChainExtractor().extract(sample_events, Granularity.FINE, task_goal="open cabinet")
        assert result.view_type == "dependency_chain"
        assert result.entries
        assert any(entry["role"] == "anchor" and entry["is_anchor"] for entry in result.entries)
        assert any(entry["role"] == "linked_previous" for entry in result.entries)

    def test_dependency_chain_granularity_sets_chain_length_caps(self):
        events = [_dependency_event(step) for step in range(10)]
        expected_lengths = {
            Granularity.COARSE: 6,
            Granularity.MEDIUM: 8,
            Granularity.FINE: 10,
        }

        for granularity, expected in expected_lengths.items():
            result = DependencyChainExtractor().extract(events, granularity)
            assert result.summary["chain_length"] == expected
            assert result.summary["anchor_step"] == 9

    def test_dependency_chain_uses_latest_event_as_anchor(self):
        events = [
            _dependency_event(0, outcome=OutcomeType.EXCEPTION, tags=["outcome:exception"]),
            _dependency_event(1, outcome=OutcomeType.NO_OBSERVED_CHANGE, tags=["unproductive_repeat"]),
            _dependency_event(2, outcome=OutcomeType.STATE_UPDATE),
        ]

        result = DependencyChainExtractor().extract(events, Granularity.MEDIUM, task_goal="mug")

        assert result.summary["anchor_step"] == 2
        assert result.entries[-1]["role"] == "anchor"

    def test_dependency_chain_forces_immediate_previous_event_into_history(self):
        events = [
            _dependency_event(0, entity="mug 1"),
            _dependency_event(1, entity="mug 1"),
            _dependency_event(2, entity="cabinet 2", outcome=OutcomeType.NO_OBSERVED_CHANGE),
            _dependency_event(3, entity="mug 1"),
        ]

        result = DependencyChainExtractor().extract(events, Granularity.COARSE)

        assert any(
            entry["step"] == 2 and entry["role"] == "linked_previous"
            for entry in result.entries
        )


class TestRenderersV3:
    @pytest.mark.parametrize(
        ("extractor", "renderer"),
        [
            (TemporalTraceExtractor(), TemporalTraceRenderer()),
            (ActionEffectExtractor(), ActionEffectRenderer()),
            (EntityStateExtractor(), EntityStateRenderer()),
            (DependencyChainExtractor(), DependencyChainRenderer()),
        ],
    )
    def test_renderers_return_images(self, sample_events, extractor, renderer):
        data = extractor.extract(sample_events, Granularity.MEDIUM)
        img = renderer.render(data)
        assert isinstance(img, Image.Image)
        assert img.width > 0
        assert img.height > 0


class TestCompilerV3:
    def test_compile_all_v3_view_types(self, event_stream_with_data):
        compiler = OpticCompiler()
        for view_type in ViewType:
            action = ViewAction(view_type, ViewScope(TimeWindow.ALL), Granularity.MEDIUM)
            image, data = compiler.compile_with_data(event_stream_with_data, action)
            assert isinstance(image, Image.Image)
            assert data.view_type in {"temporal_trace", "action_effect", "entity_state", "dependency_chain"}

    def test_compile_legacy_alias_maps_to_v3_renderer(self, event_stream_with_data):
        compiler = OpticCompiler()
        action = view_action_from_dict({
            "tau": "Diff",
            "window": "all",
            "filter": "state_change",
            "gamma": "fine",
        })
        image, data = compiler.compile_with_data(event_stream_with_data, action)
        assert isinstance(image, Image.Image)
        assert data.view_type == "entity_state"

    def test_dependency_chain_uses_unfiltered_current_event_and_previous_step(self):
        stream = EventStream(batch_size=1)
        events = [
            _dependency_event(0, entity="drawer 1", outcome=OutcomeType.EXCEPTION, tags=["outcome:exception"]),
            _dependency_event(1, entity="mug 1", outcome=OutcomeType.STATE_UPDATE),
            _dependency_event(2, entity="cabinet 2", outcome=OutcomeType.NO_OBSERVED_CHANGE),
            _dependency_event(3, entity="mug 1", outcome=OutcomeType.NO_OBSERVED_CHANGE),
        ]
        for idx, event in enumerate(events):
            raw = RawEvent(
                o_t=f"obs {idx}",
                a_t=event.action_label,
                y_t=f"result {idx}",
                m_t={"timestamp": float(idx), "step_idx": idx},
            )
            stream.append(raw, event, env_idx=0)

        action = ViewAction(
            ViewType.DEPENDENCY_CHAIN,
            ViewScope(TimeWindow.ALL, outcome_filter=OutcomeFilter.EXCEPTION),
            Granularity.MEDIUM,
        )
        _, data = OpticCompiler().compile_with_data(stream, action)

        assert data.summary["anchor_step"] == 3
        assert any(
            entry["step"] == 2 and entry["role"] == "linked_previous"
            for entry in data.entries
        )

    def test_annotator_and_stream_assign_mutually_exclusive_outcomes(self):
        stream = EventStream(batch_size=1)
        annotator = EventAnnotator()

        raw_change = RawEvent(o_t="editor", a_t="modify config", y_t="status changed")
        structured_change = StructuredEvent(
            time=0.0,
            entity="config",
            act_type="modify",
            outcome_type=OutcomeType.NO_OBSERVED_CHANGE,
            delta_s=[StateDiff("status", "pending", "done")],
        )
        stream.append(raw_change, structured_change)

        raw_no_change = RawEvent(o_t="page", a_t="look", y_t="nothing changed")
        structured_no_change = annotator(raw_no_change)
        stream.append(raw_no_change, structured_no_change)

        raw_error = RawEvent(o_t="page", a_t="click missing", y_t="Error: element not found")
        structured_error = annotator(raw_error)
        stream.append(raw_error, structured_error)

        _, structured_events = stream.snapshot(0)
        assert [event.outcome_type for event in structured_events] == [
            OutcomeType.STATE_UPDATE,
            OutcomeType.NO_OBSERVED_CHANGE,
            OutcomeType.EXCEPTION,
        ]
        assert "success" not in {event.outcome_type.name.lower() for event in structured_events}
