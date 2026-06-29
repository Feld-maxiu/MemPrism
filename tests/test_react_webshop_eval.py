from pathlib import Path

from scripts.evaluate_react_webshop_qwen import (
    build_action_history,
    build_trajectory_step_record,
    choose_admissible_action,
    format_paper_webshop_actions,
    format_react_prompt,
    normalize_env_server_url,
    parse_args,
    select_action_with_reprompt,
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


def test_choose_admissible_action_accepts_free_form_search_placeholder():
    available_actions = ["search[<your query>]"]
    response = "<think>Use core words.</think><action>search[red mug under 20]</action>"

    action, valid = choose_admissible_action(response, available_actions)

    assert action == "search[red mug under 20]"
    assert valid is True


def test_format_paper_webshop_actions_uses_free_search_and_raw_clickables():
    actions = format_paper_webshop_actions(
        {
            "has_search_bar": True,
            "clickables": ["B00123", "Buy Now", "large"],
        }
    )

    assert actions == [
        "search[<your query>]",
        "click[B00123]",
        "click[Buy Now]",
        "click[large]",
    ]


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


def test_format_react_prompt_quotes_actions_like_gigpo_env_manager():
    prompt = format_react_prompt(
        task_description="buy a red mug",
        step_count=0,
        action_history="None.",
        current_step=1,
        current_observation="Search",
        available_actions=["search[<your query>]", "click[Buy Now]"],
    )

    assert "'search[<your query>]'," in prompt
    assert "'click[Buy Now]'," in prompt


def test_parse_args_defaults_match_gigpo_webshop_except_model(monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluate_react_webshop_qwen.py"])

    args = parse_args()

    assert args.max_prompt_length == 4096
    assert args.max_response_length == 512
    assert args.max_episode_steps == 15
    assert args.history_length == 2
    assert args.max_reprompts == 0
    assert args.temperature == 0.4
    assert args.top_p == 1.0
    assert args.state_format == "text"
    assert args.human_goals == 0
    assert args.click_item_name == 0


def test_rpc_server_defaults_match_gigpo_webshop_env(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import webshop_env_rpc_server

    monkeypatch.setattr("sys.argv", ["webshop_env_rpc_server.py"])

    args = webshop_env_rpc_server.parse_args()

    assert args.max_episode_steps == 15
    assert args.state_format == "text"
    assert args.human_goals == 0
    assert args.click_item_name == 0


def test_normalize_env_server_url_strips_trailing_slashes():
    assert normalize_env_server_url("http://127.0.0.1:8765///") == "http://127.0.0.1:8765"


def test_select_action_with_reprompt_uses_second_valid_response():
    class FakePolicy:
        def __init__(self):
            self.responses = [
                "<think>Try a wrong search.</think><action>search[blue mug]</action>",
                "<think>Use the exact valid search.</think><action>search[red mug]</action>",
            ]
            self.prompts = []

        def generate(self, prompt):
            self.prompts.append(prompt)
            return self.responses.pop(0)

    policy = FakePolicy()

    action, valid, response, reprompts = select_action_with_reprompt(
        policy,
        prompt="base prompt",
        available_actions=["search[red mug]", "click[buy now]"],
        max_reprompts=1,
    )

    assert action == "search[red mug]"
    assert valid is True
    assert "Use the exact valid search" in response
    assert reprompts == 1
    assert len(policy.prompts) == 2
    assert "not an admissible action" in policy.prompts[1]


def test_build_trajectory_step_record_contains_debug_context():
    record = build_trajectory_step_record(
        idx=3,
        goal="buy a red mug",
        step=2,
        observation="results page",
        available_actions=["click[B001]", "click[Buy Now]"],
        action_history="Observation 1: home\nAction 1: search[red mug]",
        prompt="prompt text",
        response="<think>Pick item.</think><action>click[B001]</action>",
        action="click[B001]",
        valid=True,
        reprompts=0,
        reward=0.0,
        score=0.0,
        done=False,
        next_observation="product page",
        next_available_actions=["click[red]", "click[Buy Now]"],
    )

    assert record["idx"] == 3
    assert record["step"] == 2
    assert record["observation"] == "results page"
    assert record["next_observation"] == "product page"
    assert record["response"].startswith("<think>")
    assert record["available_actions"] == ["click[B001]", "click[Buy Now]"]
