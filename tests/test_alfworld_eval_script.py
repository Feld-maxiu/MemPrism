import pytest

from scripts.evaluate_optical_view_vs_text_alfworld import (
    evaluate_prediction,
    extract_admissible_commands_from_prompt,
    resolve_predicted_action,
)


def test_extract_admissible_commands_from_prompt_uses_pre_action_list():
    prompt = """
You are an expert agent operating in the ALFRED Embodied Environment.
Your admissible actions of the current situation are: ['close microwave 1'
 'examine microwave 1'
 'go to diningtable 1'
 'take apple 4 from microwave 1'].

Now it's your turn to take an action.
"""
    commands = extract_admissible_commands_from_prompt(prompt)
    assert commands == [
        "close microwave 1",
        "examine microwave 1",
        "go to diningtable 1",
        "take apple 4 from microwave 1",
    ]


def test_resolve_predicted_action_maps_label_only_to_candidate():
    candidates = [
        "close microwave 1",
        "examine microwave 1",
        "go to diningtable 1",
    ]
    assert resolve_predicted_action("A", candidates) == "close microwave 1"


def test_resolve_predicted_action_strips_label_prefix_text():
    candidates = [
        "go to cabinet 1",
        "open microwave 1",
        "go to sinkbasin 1",
    ]
    assert resolve_predicted_action("C27. open microwave 1", candidates) == "open microwave 1"


def test_evaluate_prediction_accepts_labeled_output_when_command_matches():
    candidates = [
        "go to cabinet 1",
        "go to sinkbasin 1",
        "open drawer 1",
    ]
    metrics = evaluate_prediction(
        {"action": "B. go to sinkbasin 1"},
        candidates,
        "go to sinkbasin 1",
    )
    assert metrics["valid_action"] is True
    assert metrics["exact_match"] is True


def test_memcompiler_planner_prompt_has_compact_outcome_legend():
    pytest.importorskip("torch")
    from scripts.evaluate_memcompiler_planner_alfworld import build_view_prompt

    prompt = build_view_prompt(
        goal="examine the cd with the desklamp",
        observation="On the desk 1, you see a cd 1 and a desklamp 1.",
        admissible=["examine cd 1", "use desklamp 1"],
        recent_trace_steps=4,
        history_steps=[{"action": "go to desk 1"}],
    )

    assert "`success`" in prompt
    assert "target-related object or useful target-related evidence" in prompt
    assert "not proof that the task is completed" in prompt
    assert "`unproductive_repeat`" in prompt
    assert "primary memory" in prompt
    assert "secondary evidence" in prompt
    assert "long-horizon" in prompt
    assert "only as a fallback" not in prompt
    assert "only auxiliary" not in prompt
    assert "no_change" not in prompt
    assert "no state changes" not in prompt.lower()
