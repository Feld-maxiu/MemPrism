from pathlib import Path
from types import SimpleNamespace

from scripts.evaluate_react_webshop_qwen import (
    build_action_history,
    build_webshop_env,
    build_trajectory_step_record,
    choose_admissible_action,
    extract_gigpo_task_from_observation,
    format_paper_webshop_actions,
    format_gigpo_observation,
    format_react_prompt,
    GigpoNativeWebshopWrapper,
    normalize_env_server_url,
    parse_args,
    resolve_data_file,
    select_action_with_reprompt,
)


def test_build_action_history_keeps_most_recent_pairs():
    history = [
        ("obs0\nline", "act0"),
        ("obs1\nline", "act1"),
        ("obs2", "act2\nline"),
    ]

    rendered = build_action_history(history, history_length=2)

    assert "obs0" not in rendered
    assert "act0" not in rendered
    assert rendered == "[Observation]: obs1 line [Action]: act1\n[Observation]: obs2 [Action]: act2 line"


def test_choose_admissible_action_uses_gigpo_projection_without_admissible_match():
    available_actions = ["search[red mug]", "click[buy now]"]
    response = "<think>I should search first.</think><action>search[blue mug]</action>"

    action, valid = choose_admissible_action(response, available_actions)

    assert action == "search[blue mug]"
    assert valid is True


def test_choose_admissible_action_strips_outer_quotes_by_default():
    response = "<think>Copy the listed action.</think><action>'click[search]'</action>"

    action, valid = choose_admissible_action(response, ["click[search]"])

    assert action == "click[search]"
    assert valid is True


def test_choose_admissible_action_can_preserve_outer_quotes_when_disabled():
    response = '<think>Copy the listed action.</think><action>"click[search]"</action>'

    action, valid = choose_admissible_action(
        response,
        ["click[search]"],
        normalize_action_quotes=False,
    )

    assert action == '"click[search]"'
    assert valid is True


def test_choose_admissible_action_requires_think_tags_like_gigpo_projection():
    available_actions = ["search[red mug]", "click[buy now]"]
    response = "<action>search[red mug]</action>"

    action, valid = choose_admissible_action(response, available_actions)

    assert action == "search[red mug]"
    assert valid is False


def test_choose_admissible_action_rejects_chinese_like_gigpo_projection():
    available_actions = ["search[<your query>]"]
    response = "<think>我应该搜索。</think><action>search[red mug under 20]</action>"

    action, valid = choose_admissible_action(response, available_actions)

    assert action == "search[red mug under 20]"
    assert valid is False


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


def test_format_react_prompt_uses_gigpo_history_template_after_first_step():
    prompt = format_react_prompt(
        task_description="buy a red mug",
        step_count=1,
        action_history="[Observation]: start [Action]: search[red mug]",
        current_step=2,
        current_observation="search results",
        available_actions=["click[item]", "click[buy now]"],
    )

    assert "Your task is to: buy a red mug." in prompt
    assert (
        "Prior to this step, you have already taken 1 step(s). Below are the most recent 2 observations"
        in prompt
    )
    assert "history_length} observations" not in prompt
    assert "## Current Progress" not in prompt
    assert "click[item]" in prompt
    assert "This reasoning process MUST be enclosed within <think> </think> tags." in prompt
    assert "present it within <action> </action> tags." in prompt


def test_format_react_prompt_uses_gigpo_no_history_template_on_first_step():
    prompt = format_react_prompt(
        task_description="buy a red mug",
        step_count=0,
        action_history="",
        current_step=1,
        current_observation="'Search'",
        available_actions=["search[<your query>]", "click[Buy Now]"],
    )

    assert "Prior to this step" not in prompt
    assert "Your current observation is: 'Search'." in prompt
    assert "'search[<your query>]'," in prompt
    assert "'click[Buy Now]'," in prompt


def test_gigpo_task_extraction_and_observation_formatting_remove_instruction():
    observation = "WebShop [SEP] Instruction: [SEP] buy a red mug [SEP] Search"

    task = extract_gigpo_task_from_observation(observation)
    formatted = format_gigpo_observation(observation, task)

    assert task == "buy a red mug"
    assert formatted == "'Search'"
    assert "Instruction:" not in formatted
    assert "buy a red mug" not in formatted


def test_gigpo_native_wrapper_formats_observations_and_scores():
    class FakeEnv:
        def __init__(self):
            self.reset_idx = None
            self.actions = []

        def reset(self, session):
            self.reset_idx = session
            return "WebShop [SEP] Instruction: [SEP] buy a red mug [SEP] Search", {}

        def step(self, action):
            self.actions.append(action)
            return (
                "WebShop [SEP] Instruction: [SEP] buy a red mug [SEP] Results [SEP] Item",
                0.5,
                True,
                {},
            )

        def get_available_actions(self):
            return {"has_search_bar": False, "clickables": ["Buy Now"]}

        def close(self):
            pass

    raw_env = FakeEnv()
    env = GigpoNativeWebshopWrapper(raw_env)

    observation, info = env.reset(7)
    next_observation, reward, done, next_info = env.step("click[Buy Now]")

    assert raw_env.reset_idx == 7
    assert observation == "'Search'"
    assert info["goal"] == "buy a red mug"
    assert info["valid"] == ["click[Buy Now]"]
    assert next_observation == "'Results' [SEP] 'Item'"
    assert reward == 0.0
    assert done is True
    assert next_info["score"] == 5.0
    assert next_info["task_score"] == 0.5
    assert next_info["won"] is False


def test_build_webshop_env_constructs_native_web_agent_text_env(monkeypatch):
    captured = {}

    class FakeWebAgentTextEnv:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_envs_module = SimpleNamespace(WebAgentTextEnv=FakeWebAgentTextEnv)
    monkeypatch.setitem(__import__("sys").modules, "web_agent_site.envs", fake_envs_module)

    args = SimpleNamespace(
        data_root=None,
        file_path=None,
        attr_path=None,
        state_format="text",
        num_products=None,
        human_goals=0,
        seed=11,
    )

    env = build_webshop_env(args)

    assert isinstance(env, GigpoNativeWebshopWrapper)
    assert captured["observation_mode"] == "text"
    assert captured["num_products"] is None
    assert captured["human_goals"] == 0
    assert captured["seed"] == 11


def test_resolve_data_file_prefers_webshop_cache_data_filenames(monkeypatch):
    root = Path("cache_root")
    shuffle_path = root / "data" / "items_shuffle.json"
    attr_path = root / "data" / "items_ins_v2.json"

    def fake_exists(path):
        return path in {shuffle_path, attr_path}

    monkeypatch.setattr(Path, "exists", fake_exists)

    resolved_shuffle = resolve_data_file(
        str(root),
        explicit_path=None,
        filenames=("items_shuffle.json", "items_shuffle_1000.json"),
    )
    resolved_attrs = resolve_data_file(
        str(root),
        explicit_path=None,
        filenames=("items_ins_v2.json", "items_ins_v2_1000.json"),
    )

    assert resolved_shuffle == str(shuffle_path)
    assert resolved_attrs == str(attr_path)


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


def test_format_react_prompt_has_no_extra_action_format_instructions():
    prompt = format_react_prompt(
        task_description="buy a red mug",
        step_count=0,
        action_history="None.",
        current_step=1,
        current_observation="Search",
        available_actions=["search[<your query>]", "click[Buy Now]"],
    )

    assert "replace <your query>" not in prompt
    assert "exactly copy one listed click action" not in prompt


def test_parse_args_defaults_match_gigpo_webshop_except_model(monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluate_react_webshop_qwen.py"])

    args = parse_args()

    assert args.max_prompt_length == 4096
    assert args.max_response_length == 512
    assert args.max_episode_steps == 15
    assert args.history_length == 2
    assert args.max_reprompts == 2
    assert args.temperature == 0.4
    assert args.top_p == 1.0
    assert args.state_format == "text"
    assert args.human_goals == 0
    assert args.click_item_name == 0
    assert args.normalize_action_quotes is True


def test_parse_args_can_disable_action_quote_normalization(monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluate_react_webshop_qwen.py", "--no-normalize-action-quotes"])

    args = parse_args()

    assert args.normalize_action_quotes is False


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
                "<action>search[blue mug]</action>",
                "<think>Use tagged search.</think><action>search[red mug]</action>",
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
    assert "Use tagged search" in response
    assert reprompts == 1
    assert len(policy.prompts) == 2
    assert "not an admissible action" in policy.prompts[1]


def test_select_action_with_reprompt_normalizes_action_quotes_by_default():
    class FakePolicy:
        def generate(self, prompt):
            return "<think>Copy the listed action.</think><action>'click[search]'</action>"

    action, valid, _, reprompts = select_action_with_reprompt(
        FakePolicy(),
        prompt="base prompt",
        available_actions=["click[search]"],
        max_reprompts=0,
    )

    assert action == "click[search]"
    assert valid is True
    assert reprompts == 0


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
