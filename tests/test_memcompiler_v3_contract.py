from PIL import Image

from agent_system.event_stream.annotator import EventAnnotator
from agent_system.event_stream.events import OutcomeType, RawEvent, StateDiff, StructuredEvent
from agent_system.event_stream.event_stream import EventStream
from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_compiler.extractors import (
    ActionEffectExtractor,
    DependencyChainExtractor,
    EntityStateExtractor,
    TemporalTraceExtractor,
)
from agent_system.view_compiler.view_types import (
    ALL_VIEW_ACTIONS,
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewScope,
    ViewType,
    get_action_by_index,
    get_action_space_description,
    get_action_space_size,
    view_action_from_dict,
    view_action_to_dict,
)


def _event(step, entity, act_type, outcome, deltas=None, tags=None, action_label=None):
    ev = StructuredEvent(
        time=float(step),
        entity=entity,
        act_type=act_type,
        outcome_type=outcome,
        delta_s=deltas or [],
        tags=tags or [],
    )
    ev.step_idx = step
    ev.action_label = action_label or act_type.name.lower()
    ev.raw_action = ev.action_label
    return ev


def test_view_action_space_matches_v3_contract():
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
    assert get_action_space_size() == 144
    assert len(ALL_VIEW_ACTIONS) == 144
    assert get_action_by_index(143).action_index == 143

    space = get_action_space_description()
    assert space["tau"] == ["TemporalTrace", "ActionEffect", "EntityState", "DependencyChain"]
    assert space["sigma"]["filter"] == ["all", "exception", "state_update", "no_observed_change"]
    assert space["num_actions"] == 144

    legacy = view_action_from_dict({
        "tau": "ActionOutcome",
        "window": "recent_short",
        "filter": "failure",
        "gamma": "medium",
    })
    assert view_action_to_dict(legacy) == {
        "tau": "ActionEffect",
        "window": "recent_short",
        "filter": "exception",
        "gamma": "medium",
    }


def test_outcome_type_is_three_way_and_success_is_a_tag():
    assert list(OutcomeType) == [
        OutcomeType.EXCEPTION,
        OutcomeType.STATE_UPDATE,
        OutcomeType.NO_OBSERVED_CHANGE,
    ]

    annotator = EventAnnotator()
    exception = annotator(RawEvent(o_t="", a_t="open drawer", y_t="Traceback: crash"))
    no_change = annotator(RawEvent(o_t="", a_t="look", y_t="Nothing special happened."))
    assert exception.outcome_type == OutcomeType.EXCEPTION
    assert no_change.outcome_type == OutcomeType.NO_OBSERVED_CHANGE

    stream = EventStream(batch_size=1)
    raw = RawEvent(
        o_t="",
        a_t="take cd 1",
        y_t="You pick up the cd 1.",
        m_t={"task_entities": ["cd 1"]},
    )
    structured = StructuredEvent(
        time=0.0,
        entity="cd 1",
        act_type="click",
        outcome_type=OutcomeType.STATE_UPDATE,
        delta_s=[StateDiff("held_state", None, "cd 1")],
    )
    stream.append(raw, structured)
    assert structured.outcome_type == OutcomeType.STATE_UPDATE
    assert "success" in structured.tags
    assert "outcome:success" not in structured.tags


def test_extractors_emit_v3_structures():
    events = [
        _event(0, "drawer 1", "modify", OutcomeType.STATE_UPDATE, [StateDiff("drawer 1:state", None, "open")], action_label="open drawer 1"),
        _event(1, "drawer 1", "retrieve", OutcomeType.NO_OBSERVED_CHANGE, action_label="examine drawer 1"),
        _event(2, "drawer 1", "retrieve", OutcomeType.NO_OBSERVED_CHANGE, tags=["unproductive_repeat"], action_label="examine drawer 1"),
        _event(3, "cd 1", "click", OutcomeType.STATE_UPDATE, [StateDiff("held_state", None, "cd 1")], action_label="take cd 1"),
    ]

    temporal = TemporalTraceExtractor().extract(events, Granularity.FINE)
    assert temporal.view_type == "temporal_trace"
    assert {"step", "time", "action_label", "outcome_type", "delta_keys"}.issubset(temporal.entries[0])

    action_effect = ActionEffectExtractor().extract(events, Granularity.FINE)
    assert action_effect.view_type == "action_effect"
    drawer_group = next(e for e in action_effect.entries if e["entity"] == "drawer 1" and e["action_type"].endswith("retrieve"))
    assert drawer_group["action_type"].endswith("retrieve")
    assert [attempt["attempt"] for attempt in drawer_group["attempts"]] == [1, 2]
    assert drawer_group["action_group"] == "inspect"

    entity_state = EntityStateExtractor().extract(events, Granularity.FINE)
    assert entity_state.view_type == "entity_state"
    assert all("old_value" not in entry for entry in entity_state.entries)
    assert any(entry["new_value"] == "open" for entry in entity_state.entries)
    assert any(
        entry["object"] == "cd 1" and entry["attribute"] == "held_state"
        for entry in entity_state.entries
    )

    dependency = DependencyChainExtractor().extract(events, Granularity.MEDIUM)
    assert dependency.view_type == "dependency_chain"
    assert dependency.summary["anchor_step"] == 2
    assert any(entry["role"] == "anchor" for entry in dependency.entries)
    assert any(entry["role"] == "linked_previous" for entry in dependency.entries)


def test_compiler_registers_only_four_v3_view_types():
    stream = EventStream(batch_size=1)
    for idx, ev in enumerate([
        _event(0, "drawer 1", "modify", OutcomeType.STATE_UPDATE, [StateDiff("drawer 1:state", None, "open")]),
        _event(1, "drawer 1", "retrieve", OutcomeType.NO_OBSERVED_CHANGE),
    ]):
        stream.append(RawEvent(o_t="", a_t=ev.action_label, y_t="", m_t={"step_idx": idx}), ev)

    compiler = OpticCompiler()
    for view_type in ViewType:
        image = compiler.compile(
            stream,
            ViewAction(view_type, ViewScope(TimeWindow.ALL, outcome_filter=OutcomeFilter.ALL), Granularity.MEDIUM),
        )
        assert isinstance(image, Image.Image)
