from scripts.evaluate_react_webshop_qwen import (
    build_action_history,
    choose_admissible_action,
    format_react_prompt,
    normalize_env_server_url,
)


def test_build_action_history_keeps_most_recent_pairs():
    history = [
        ("obs0", "act0"),
        ("obs1", "act1"),
        ("obs2", "act2"),
    ]

    rendered = build_action_history(history, history_length=2)

    assert "obs0" not in rendered
    assert "act0" not in rendered
    assert "obs1" in rendered
    assert "act1" in rendered
    assert "obs2" in rendered
    assert "act2" in rendered


def test_choose_admissible_action_requires_exact_available_action():
    available_actions = ["search[red mug]", "click[buy now]"]
    response = "<think>I should search first.</think><action>search[red mug]</action>"

    action, valid = choose_admissible_action(response, available_actions)

    assert action == "search[red mug]"
    assert valid is True


def test_choose_admissible_action_marks_invalid_action():
    available_actions = ["search[red mug]", "click[buy now]"]
    response = "<think>I should search first.</think><action>search[blue mug]</action>"

    action, valid = choose_admissible_action(response, available_actions)

    assert action == "search[blue mug]"
    assert valid is False


def test_format_react_prompt_matches_requested_template_fields():
    prompt = format_react_prompt(
        task_description="buy a red mug",
        step_count=1,
        action_history="Observation 0: start\nAction 0: search[red mug]",
        current_step=2,
        current_observation="search results",
        available_actions=["click[item]", "click[buy now]"],
    )

    assert "Your task is to: buy a red mug." in prompt
    assert "Prior to this step, you have already taken 1 step(s)." in prompt
    assert "history_length} observations" not in prompt
    assert "click[item]" in prompt
    assert "<think> </think>" in prompt
    assert "<action> </action>" in prompt


def test_normalize_env_server_url_strips_trailing_slashes():
    assert normalize_env_server_url("http://127.0.0.1:8765///") == "http://127.0.0.1:8765"
