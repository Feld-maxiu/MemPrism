#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V3 scenario smoke test for the MemCompiler event stream.

Run directly:
    python tests/test_event_stream_scenario.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_system.event_stream import (
    EventAnnotator,
    EventStream,
    OutcomeType,
    RawEvent,
    ScopeFilter,
    StateDiff,
    StructuredEvent,
)


def print_header(title):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def print_event(step, raw, structured):
    print(f"\n  Step {step}:")
    print(f"    o_t: {raw.o_t}")
    print(f"    a_t: {raw.a_t}")
    print(f"    y_t: {raw.y_t}")
    print(f"    entity:  {structured.entity}")
    print(f"    action:  {structured.act_type.name.lower()}")
    print(f"    outcome: {structured.outcome_type.name.lower()}")
    print(f"    delta_s: {[str(d) for d in structured.delta_s]}")
    print(f"    tags:    {structured.tags}")


def main():
    print_header("MemCompiler V3 Event Stream Scenario")
    stream = EventStream(batch_size=1)
    annotator = EventAnnotator()

    raw1 = RawEvent(
        o_t="Blank page",
        a_t="navigate to https://example.com",
        y_t="Page loaded. Search box is visible.",
        m_t={"timestamp": 1000.0, "env_idx": 0},
    )
    se1 = annotator(raw1)
    stream.append(raw1, se1, env_idx=0)
    print_event(1, raw1, se1)
    assert se1.act_type == "navigate"
    assert se1.outcome_type == OutcomeType.NO_OBSERVED_CHANGE

    raw2 = RawEvent(
        o_t="Search page",
        a_t="type input[search_box] with wireless headphones",
        y_t="Search box contains wireless headphones.",
        m_t={"timestamp": 1001.0, "env_idx": 0},
    )
    se2 = annotator(raw2)
    stream.append(raw2, se2, env_idx=0)
    print_event(2, raw2, se2)
    assert se2.act_type == "input"
    assert se2.outcome_type == OutcomeType.NO_OBSERVED_CHANGE

    raw3 = RawEvent(
        o_t="Results page",
        a_t="click[product_100]",
        y_t="Error: Element not found. Only 50 products on this page.",
        m_t={"timestamp": 1002.0, "env_idx": 0},
    )
    se3 = annotator(raw3)
    stream.append(raw3, se3, env_idx=0)
    print_event(3, raw3, se3)
    assert se3.outcome_type == OutcomeType.EXCEPTION
    assert "needs_attention" in se3.tags

    raw4 = RawEvent(
        o_t="Product page",
        a_t="click[add_to_cart_button]",
        y_t="Added to cart.",
        m_t={"timestamp": 1003.0, "env_idx": 0},
    )
    se4 = StructuredEvent(
        time=1003.0,
        entity="cart",
        act_type="click",
        outcome_type=OutcomeType.NO_OBSERVED_CHANGE,
        delta_s=[StateDiff("cart:quantity", 0, 1)],
    )
    stream.append(raw4, se4, env_idx=0)
    print_event(4, raw4, se4)
    assert se4.outcome_type == OutcomeType.STATE_UPDATE
    assert "has_delta" in se4.tags
    assert "outcome:state_update" in se4.tags

    raw5 = RawEvent(
        o_t="Drawer 2 is closed.",
        a_t="open drawer 2",
        y_t="You open drawer 2. In it, you see a toiletpaper 1.",
        m_t={"timestamp": 1004.0, "env_idx": 0, "task_entities": ["toiletpaper 1"]},
    )
    se5 = StructuredEvent(
        time=1004.0,
        entity="drawer 2",
        act_type="modify",
        outcome_type=OutcomeType.NO_OBSERVED_CHANGE,
        delta_s=[],
    )
    stream.append(raw5, se5, env_idx=0)
    print_event(5, raw5, se5)
    assert se5.outcome_type == OutcomeType.NO_OBSERVED_CHANGE
    assert "success" in se5.tags
    assert "outcome:success" not in se5.tags

    print_header("ScopeFilter checks")
    exception_events = ScopeFilter(outcome_types={OutcomeType.EXCEPTION}).apply(stream, env_idx=0)
    state_updates = ScopeFilter(outcome_types={OutcomeType.STATE_UPDATE}).apply(stream, env_idx=0)
    no_observed_changes = ScopeFilter(outcome_types={OutcomeType.NO_OBSERVED_CHANGE}).apply(stream, env_idx=0)
    deltas = ScopeFilter(has_delta=True).apply(stream, env_idx=0)

    assert exception_events.steps_for(0) == 1
    assert state_updates.steps_for(0) == 1
    assert no_observed_changes.steps_for(0) == 3
    assert deltas.steps_for(0) == 1
    assert stream.steps_for(0) == 5

    print("  OK exception/state_update/no_observed_change filters work")
    print("  OK success is a display tag, not an outcome_type")
    print("  OK filtering does not mutate the source stream")


if __name__ == "__main__":
    main()
