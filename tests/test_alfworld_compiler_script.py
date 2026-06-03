# Copyright 2026 MemCompiler Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import json

from agent_system.event_stream.annotator import EventAnnotator
from agent_system.view_compiler.extractors import ActionEffectExtractor, TemporalTraceExtractor
from agent_system.view_compiler.view_types import Granularity
from scripts.test_compiler_on_alfworld import (
    _make_task_actions,
    build_alfworld_event_stream,
)


def test_high_pddl_is_not_repeated_unless_requested():
    high_pddl = [
        {"discrete_action": {"action": "GotoLocation", "args": ["toilet"]}},
        {"discrete_action": {"action": "PickupObject", "args": ["toiletpaper"]}},
        {"discrete_action": {"action": "GotoLocation", "args": ["toiletpaperhanger"]}},
        {"discrete_action": {"action": "PutObject", "args": ["toiletpaper", "toiletpaperhanger"]}},
    ]

    selected = _make_task_actions(
        "pick_and_place_simple",
        high_pddl,
        [],
        max_steps=24,
    )
    assert selected.source == "high_pddl"
    assert selected.repeated is False
    assert len(selected.actions) == 4

    repeated = _make_task_actions(
        "pick_and_place_simple",
        high_pddl,
        [],
        max_steps=24,
        repeat_actions_for_demo=True,
    )
    assert repeated.source == "high_pddl_repeated"
    assert repeated.repeated is True
    assert len(repeated.actions) == 24


def test_model_driven_phi_preserves_real_alfworld_entities():
    high_pddl = [
        {"discrete_action": {"action": "GotoLocation", "args": ["toilet"]}},
        {"discrete_action": {"action": "PickupObject", "args": ["toiletpaper"]}},
        {"discrete_action": {"action": "GotoLocation", "args": ["toiletpaperhanger"]}},
        {"discrete_action": {"action": "PutObject", "args": ["toiletpaper", "toiletpaperhanger"]}},
        {"discrete_action": {"action": "GotoLocation", "args": ["garbagecan"]}},
        {"discrete_action": {"action": "PickupObject", "args": ["cloth"]}},
        {"discrete_action": {"action": "GotoLocation", "args": ["cart"]}},
        {"discrete_action": {"action": "PutObject", "args": ["cloth", "cart"]}},
    ]

    def mock_phi(prompt: str) -> str:
        event_json = prompt.split("EVENT:\n", 1)[1]
        action = json.loads(event_json)["action"]
        if action == "PickupObject toiletpaper":
            data = {
                "entity": "toiletpaper",
                "act_type": "click",
                "outcome_type": "success",
                "delta_s": [{"key": "held:toiletpaper", "old_value": "available", "new_value": "held"}],
            }
        elif action == "PutObject toiletpaper toiletpaperhanger":
            data = {
                "entity": "toiletpaper",
                "act_type": "submit",
                "outcome_type": "success",
                "delta_s": [{"key": "place:toiletpaper", "old_value": "held", "new_value": "toiletpaperhanger"}],
            }
        elif action == "GotoLocation garbagecan":
            data = {
                "entity": "garbagecan",
                "act_type": "navigate",
                "outcome_type": "success",
                "delta_s": [{"key": "location", "old_value": "unknown", "new_value": "garbagecan"}],
            }
        elif action == "PickupObject cloth":
            data = {
                "entity": "cloth",
                "act_type": "click",
                "outcome_type": "success",
                "delta_s": [{"key": "held:cloth", "old_value": "available", "new_value": "held"}],
            }
        elif action == "PutObject cloth cart":
            data = {
                "entity": "cloth",
                "act_type": "submit",
                "outcome_type": "success",
                "delta_s": [{"key": "place:cloth", "old_value": "held", "new_value": "cart"}],
            }
        else:
            data = {
                "entity": "unknown",
                "act_type": "navigate",
                "outcome_type": "success",
                "delta_s": [],
            }
        return json.dumps(data)

    annotator = EventAnnotator(model_fn=mock_phi, model_first=True, model_input="prompt")
    stream, _, actions, audit = build_alfworld_event_stream(
        {
            "task_type": "pick_and_place_simple",
            "task_desc": "move real ALFWorld objects",
            "high_pddl": high_pddl,
            "low_actions": [],
            "task_id": "mock",
        },
        max_steps=24,
        failure_prob=0.0,
        seed=7,
        annotator=annotator,
        model_driven_phi=True,
    )

    assert len(actions) == len(high_pddl)
    assert audit["action_source"] == "high_pddl"
    assert audit["phi_mode"] == "model"

    structured = [stream.get_structured(0, i) for i in range(stream.steps_for(0))]
    entities = {ev.entity for ev in structured}
    delta_keys = {sd.key for ev in structured for sd in ev.delta_s}
    delta_values = {str(sd.new_value) for ev in structured for sd in ev.delta_s}

    assert {"toiletpaper", "cloth", "garbagecan"}.issubset(entities)
    assert "mug 1" not in entities
    assert {"held:toiletpaper", "place:toiletpaper", "held:cloth", "place:cloth"}.issubset(delta_keys)
    assert {"toiletpaperhanger", "cart"}.issubset(delta_values)

    temporal_trace = TemporalTraceExtractor().extract(structured, Granularity.FINE)
    action_effect = ActionEffectExtractor().extract(structured, Granularity.FINE)
    assert temporal_trace.entries[0]["action_label"] == "GotoLocation toilet"
    assert action_effect.entries[1]["action"] == "PickupObject toiletpaper"
