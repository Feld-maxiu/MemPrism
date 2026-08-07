import inspect
from pathlib import Path

from PIL import Image

from agent_system.event_stream.annotator import EventAnnotator
from agent_system.event_stream.events import OutcomeType, RawEvent, StateDiff, StructuredEvent
from agent_system.event_stream.event_stream import EventStream
from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_compiler.view_types import (
    EntityFilter,
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewScope,
    ViewType,
)
from scripts.evaluate_optical_view_vs_text_alfworld import run_evaluation as run_alfworld_evaluation
from scripts.evaluate_optical_view_vs_text_mind2web import build_text_prompt as build_mind2web_prompt
from scripts.recent_trace_rendering import (
    COLOR_BG,
    _relative_step_label,
    build_recent_trace_records,
    render_recent_trace_image,
    stack_recent_trace_on_view,
)


def test_recent_trace_records_keep_requested_raw_fields():
    steps = [
        {"o_t": "obs0", "a_t": "act0", "y_t": "res0"},
        {"o_t": "obs1", "a_t": "act1", "y_t": "res1"},
        {"o_t": "obs2", "a_t": "act2", "y_t": "res2"},
        {"o_t": "obs3", "a_t": "act3", "y_t": "res3"},
        {"o_t": "obs4", "a_t": "act4", "y_t": "res4"},
    ]

    records = build_recent_trace_records(
        steps,
        current_step=5,
        step_count=4,
        observation_limit=100,
        action_limit=100,
        result_limit=100,
    )

    assert [r["step"] for r in records] == [1, 2, 3, 4]
    assert records[0]["fields"] == [("o_t", "obs1"), ("a_t", "act1"), ("y_t", "res1")]
    assert records[-1]["fields"] == [("o_t", "obs4"), ("a_t", "act4"), ("y_t", "res4")]


def test_alfworld_recent_trace_default_matches_text_history_window():
    params = inspect.signature(run_alfworld_evaluation).parameters
    assert params["recent_trace_steps"].default == 4


def test_recent_trace_uses_relative_step_labels():
    assert _relative_step_label(1) == "Previous Step"
    assert _relative_step_label(2) == "Two Steps Ago"
    assert _relative_step_label(4) == "4 Steps Ago"


def test_recent_trace_records_empty_without_history():
    records = build_recent_trace_records(
        [{"o_t": "current", "a_t": "act", "y_t": "res"}],
        current_step=0,
        step_count=2,
    )
    assert records == []


def test_recent_trace_render_and_stack_keeps_recent_trace_dominant():
    records = build_recent_trace_records(
        [
            {"o_t": "obs0", "a_t": "act0", "y_t": "res0"},
            {"o_t": "obs1", "a_t": "act1", "y_t": "res1"},
            {"o_t": "obs2", "a_t": "act2", "y_t": "res2"},
            {"o_t": "obs3", "a_t": "act3", "y_t": "res3"},
        ],
        current_step=4,
        step_count=4,
    )
    trace = render_recent_trace_image(records, width=640)
    view = Image.new("RGB", (640, 120), (240, 240, 240))

    combined = stack_recent_trace_on_view(trace, view)

    assert trace is not None
    assert combined is not None
    assert combined.width >= 640
    assert combined.height > view.height
    assert combined.info["recent_trace_height"] / combined.height > 0.45


def test_recent_trace_render_orders_oldest_to_newest():
    records = build_recent_trace_records(
        [
            {"o_t": "obs0", "a_t": "act0", "y_t": "res0"},
            {"o_t": "obs1", "a_t": "act1", "y_t": "res1"},
            {"o_t": "obs2", "a_t": "act2", "y_t": "res2"},
            {"o_t": "obs3", "a_t": "act3", "y_t": "res3"},
        ],
        current_step=4,
        step_count=4,
    )
    trace = render_recent_trace_image(records, width=640)

    assert trace is not None
    assert trace.info["recent_trace_labels"] == [
        "4 Steps Ago",
        "3 Steps Ago",
        "Two Steps Ago",
        "Previous Step",
    ]


def test_recent_trace_render_has_no_dark_header_bar():
    records = build_recent_trace_records(
        [{"o_t": "obs0", "a_t": "act0", "y_t": "res0"}],
        current_step=1,
        step_count=1,
    )
    trace = render_recent_trace_image(records, width=640)
    assert trace is not None
    assert trace.getpixel((0, 0)) == COLOR_BG


def test_recent_trace_render_is_dense_for_short_history():
    records = build_recent_trace_records(
        [
            {"o_t": "obs0", "a_t": "act0", "y_t": "res0"},
            {"o_t": "obs1", "a_t": "act1", "y_t": "res1"},
        ],
        current_step=2,
        step_count=2,
    )
    trace = render_recent_trace_image(records, width=640)
    assert trace is not None
    assert trace.height < 230


def test_recent_trace_only_returns_trace_image():
    trace = render_recent_trace_image(
        [{"step": 0, "fields": [("o_t", "obs"), ("a_t", "act"), ("y_t", "res")]}],
        width=640,
    )
    combined = stack_recent_trace_on_view(trace, None)
    assert combined is trace


def test_mind2web_view_prompt_has_current_raw_but_no_recent_text_history():
    prompt = build_mind2web_prompt(
        "goal",
        {"html_context": [], "operation_hint": {"op": "CLICK"}},
        [{"o_t": "previous obs", "a_t": "previous action", "y_t": "previous result"}],
        1,
        [{"tag": "button", "backend_node_id": "123", "attributes": {}, "snippet": ""}],
        include_history=False,
        current_obs_raw="CURRENT RAW OBS",
    )

    assert "## Current Page Observation (Raw)" in prompt
    assert "CURRENT RAW OBS" in prompt
    assert "## Most Recent Step (Text)" not in prompt
    assert "previous action" not in prompt
