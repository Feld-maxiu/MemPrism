import importlib.util
from pathlib import Path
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
