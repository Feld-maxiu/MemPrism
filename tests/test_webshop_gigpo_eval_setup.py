import importlib.util
import sys
import types
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import patch


def test_simple_memory_fetch_normalizes_newlines():
    from agent_system.memory.memory import SimpleMemory

    memory = SimpleMemory()
    memory.reset(batch_size=1)
    memory.store_item(
        0,
        {
            "text_obs": "first line\nsecond line",
            "action": "click[item 1]\nconfirm",
        },
    )

    contexts, valid_lengths = memory.fetch(history_length=2)

    assert contexts == [
        "[Observation]: first line second line [Action]: click[item 1] confirm"
    ]
    assert valid_lengths == [1]


def test_search_memory_fetch_normalizes_newlines():
    from agent_system.memory.memory import SearchMemory

    memory = SearchMemory()
    memory.reset(batch_size=1)
    memory.store(
        {
            "obs": ["result line 1\nresult line 2"],
            "act": ["search[item]\nopen"],
        }
    )

    contexts, valid_lengths = memory.fetch(
        history_length=2,
        obs_key="obs",
        action_key="act",
    )

    assert contexts == ["search[item] open result line 1 result line 2\n"]
    assert valid_lengths == [1]


def test_webshop_eval_script_uses_expected_gigpo_defaults():
    script_path = Path("scripts/run_gigpo_webshop_qwen25vl7b_eval.sh")
    script_text = script_path.read_text(encoding="utf-8")

    assert 'HISTORY_LENGTH="${HISTORY_LENGTH:-2}"' in script_text
    assert 'MAX_STEPS="${MAX_STEPS:-15}"' in script_text
    assert 'MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-6000}"' in script_text
    assert 'MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"' in script_text
    assert 'data.max_prompt_length="${MAX_PROMPT_LENGTH}"' in script_text
    assert 'data.max_response_length="${MAX_RESPONSE_LENGTH}"' in script_text
    assert 'trainer.validation_data_dir="${VALIDATION_DATA_DIR}"' in script_text
    assert 'trainer.n_gpus_per_node=4' in script_text
    assert 'actor_rollout_ref.rollout.tensor_model_parallel_size=4' in script_text


def test_resolve_webshop_data_paths_falls_back_to_full_files_when_small_files_missing():
    module_path = Path("agent_system/environments/env_package/webshop/path_utils.py")
    spec = importlib.util.spec_from_file_location("webshop_path_utils", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    resolve_webshop_data_paths = module.resolve_webshop_data_paths

    data_root = "/cache/webshop/data"
    existing_paths = {
        "/cache/webshop/data/items_shuffle.json",
        "/cache/webshop/data/items_ins_v2.json",
    }
    normalize = lambda path: path.replace("\\", "/")

    with patch.object(module.os.path, "isdir", side_effect=lambda path: normalize(path) == data_root):
        with patch.object(module.os.path, "exists", side_effect=lambda path: normalize(path) in existing_paths):
            file_path, attr_path = resolve_webshop_data_paths(
                use_small=True,
                data_root="/cache/webshop",
                package_data_dir="/missing/package_data",
            )

    assert normalize(file_path) == "/cache/webshop/data/items_shuffle.json"
    assert normalize(attr_path) == "/cache/webshop/data/items_ins_v2.json"


def _load_webshop_environment_manager():
    import importlib

    fake_torch = types.SimpleNamespace(
        Tensor=type("FakeTensor", (), {}),
        manual_seed=lambda seed: None,
    )
    fake_omegaconf = types.SimpleNamespace(OmegaConf=object())

    with patch.dict(sys.modules, {"torch": fake_torch, "omegaconf": fake_omegaconf}):
        module = importlib.import_module("agent_system.environments.env_manager")
        module = importlib.reload(module)
        return module.WebshopEnvironmentManager


def test_webshop_prompt_with_history_matches_paper_wording():
    WebshopEnvironmentManager = _load_webshop_environment_manager()

    config = SimpleNamespace(env=SimpleNamespace(history_length=2), ocr=None)
    manager = WebshopEnvironmentManager(envs=object(), projection_f=lambda actions: actions, config=config)
    manager.tasks = ["storage ottoman bench"]
    manager.memory.reset(batch_size=1)
    manager.memory.store_item(
        0,
        {
            "text_obs": "'Back to Search' [SEP] 'storage bench' [SEP] 'Price: $80.00'",
            "action": "search[storage ottoman bench]",
        },
    )
    manager.memory.store_item(
        0,
        {
            "text_obs": "'Back to Search' [SEP] '40*40*43cm' [SEP] 'Price: $80.00'",
            "action": "click[40*40*43cm]",
        },
    )

    prompt = manager.build_text_obs(
        ["'Back to Search' [SEP] 'Buy Now' [SEP] 'Price: $80.00'"],
        [
            {
                "available_actions": {
                    "has_search_bar": True,
                    "clickables": ["back to search", "buy now"],
                }
            }
        ],
        init=False,
    )[0]

    expected = dedent(
        """
        You are an expert autonomous agent operating in the WebShop e-commerce environment.
        Your task is to: storage ottoman bench. Prior to this step, you have already taken 2
        step(s). Below are the most recent 2 observations and the corresponding
        actions you took: Observation 1: 'Back to Search' [SEP] 'storage bench' [SEP] 'Price: $80.00'. Action 1: search[storage ottoman bench]. Observation 2: 'Back to Search' [SEP] '40*40*43cm' [SEP] 'Price: $80.00'. Action 2: click[40*40*43cm]. You are now at step 3 and your current
        observation is: 'Back to Search' [SEP] 'Buy Now' [SEP] 'Price: $80.00'. Your admissible actions for the current situation are:
        ['search[<your query>]', 'click[back to search]', 'click[buy now]'].
        Now it's your turn to take one action for the current step. You should first reason step-by-step
        about the current situation, then think carefully which admissible action best advances the
        shopping goal. This reasoning process MUST be enclosed within <think> </think> tags.
        Once you've finished your reasoning, you should choose an admissible action for current step
        and present it within <action> </action> tags.
        """
    ).strip()

    assert prompt.strip() == expected


def test_webshop_prompt_without_history_matches_paper_wording():
    WebshopEnvironmentManager = _load_webshop_environment_manager()

    config = SimpleNamespace(env=SimpleNamespace(history_length=2), ocr=None)
    manager = WebshopEnvironmentManager(envs=object(), projection_f=lambda actions: actions, config=config)
    manager.tasks = ["storage ottoman bench"]

    prompt = manager.build_text_obs(
        ["'Back to Search' [SEP] 'Buy Now' [SEP] 'Price: $80.00'"],
        [
            {
                "available_actions": {
                    "has_search_bar": False,
                    "clickables": ["back to search", "buy now"],
                }
            }
        ],
        init=True,
    )[0]

    expected = dedent(
        """
        You are an expert autonomous agent operating in the WebShop e-commerce environment.
        Your task is to: storage ottoman bench. Your current observation is: 'Back to Search' [SEP] 'Buy Now' [SEP] 'Price: $80.00'. Your admissible actions for the current situation are:
        ['click[back to search]', 'click[buy now]'].
        Now it's your turn to take one action for the current step. You should first reason step-by-step
        about the current situation, then think carefully which admissible action best advances the
        shopping goal. This reasoning process MUST be enclosed within <think> </think> tags.
        Once you've finished your reasoning, you should choose an admissible action for current step
        and present it within <action> </action> tags.
        """
    ).strip()

    assert prompt.strip() == expected


def test_webshop_invalid_action_reprompt_matches_prompt_style():
    module_path = Path("agent_system/environments/prompts/webshop.py")
    spec = importlib.util.spec_from_file_location("webshop_prompts", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    build_webshop_invalid_action_reprompt = module.build_webshop_invalid_action_reprompt

    reprompt = build_webshop_invalid_action_reprompt(
        raw_action="click[wrong item]",
        available_actions="'search[<your query>]', 'click[back to search]', 'click[buy now]'",
    )

    expected = dedent(
        """
        Your previous action was: click[wrong item]. That action is not in the admissible actions for the current situation. Your admissible actions for the current situation are:
        ['search[<your query>]', 'click[back to search]', 'click[buy now]'].
        Now it's your turn to take one action for the current step. You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. This reasoning process MUST be enclosed within <think> </think> tags.
        Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
        """
    ).strip()

    assert reprompt == expected


def test_webshop_prompt_truncates_history_instead_of_dropping_it():
    WebshopEnvironmentManager = _load_webshop_environment_manager()

    config = SimpleNamespace(env=SimpleNamespace(history_length=2), ocr=None)
    manager = WebshopEnvironmentManager(envs=object(), projection_f=lambda actions: actions, config=config)
    manager.MAX_PROMPT_CHAR_LENGTH = 1100
    manager.tasks = ["storage ottoman bench"]
    manager.memory.reset(batch_size=1)
    manager.memory.store_item(
        0,
        {
            "text_obs": "A" * 700,
            "action": "search[storage ottoman bench]",
        },
    )
    manager.memory.store_item(
        0,
        {
            "text_obs": "B" * 700,
            "action": "click[40*40*43cm]",
        },
    )

    prompt = manager.build_text_obs(
        ["'Back to Search' [SEP] '" + ("C" * 300) + "'"],
        [
            {
                "available_actions": {
                    "has_search_bar": False,
                    "clickables": ["back to search", "buy now"],
                }
            }
        ],
        init=False,
    )[0]

    assert "Prior to this step" in prompt
    assert "Observation 1:" in prompt
    assert "Observation 2:" in prompt
    assert "..." in prompt
    assert len(prompt) <= manager.MAX_PROMPT_CHAR_LENGTH


def test_webshop_eval_batch_sizes_cover_official_test_split():
    module_path = Path("agent_system/environments/env_package/webshop/envs.py")
    spec = importlib.util.spec_from_file_location("webshop_envs", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None

    fake_ray = types.SimpleNamespace(is_initialized=lambda: True)
    fake_gym = types.SimpleNamespace(Env=object)
    with patch.dict(sys.modules, {"ray": fake_ray, "gym": fake_gym}):
        spec.loader.exec_module(module)

    batch_sizes = module.build_webshop_eval_batch_sizes(500, 16)

    assert batch_sizes == ([16] * 31) + [4]
    assert sum(batch_sizes) == 500


def test_webshop_eval_goal_indices_cover_official_test_split_in_order():
    module_path = Path("agent_system/environments/env_package/webshop/envs.py")
    spec = importlib.util.spec_from_file_location("webshop_envs", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None

    fake_ray = types.SimpleNamespace(is_initialized=lambda: True)
    fake_gym = types.SimpleNamespace(Env=object)
    with patch.dict(sys.modules, {"ray": fake_ray, "gym": fake_gym}):
        spec.loader.exec_module(module)

    take_indices = module._take_sequential_goal_indices

    collected = []
    cursor = 0
    for batch_size in ([16] * 31) + [4]:
        indices, cursor = take_indices(range(500), cursor, batch_size)
        collected.extend(indices)

    assert collected == list(range(500))
    assert cursor == 0
