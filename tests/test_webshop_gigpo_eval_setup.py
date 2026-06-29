from pathlib import Path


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
