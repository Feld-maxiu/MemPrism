from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from scripts.evaluate_memcompiler_planner_alfworld import response_usage_int, summarize_metrics


def test_response_usage_int_reads_openai_usage_field():
    result = {"usage": {"prompt_tokens": "123", "completion_tokens": 7}}

    assert response_usage_int(result, "prompt_tokens") == 123
    assert response_usage_int(result, "completion_tokens") == 7
    assert response_usage_int(result, "missing") is None
    assert response_usage_int({}, "prompt_tokens") is None


def test_summarize_metrics_reports_prompt_tokens_per_env_step():
    args = argparse.Namespace(
        split="eval_in_distribution",
        env_num=2,
        max_steps=50,
        planner_checkpoint=Path("checkpoints/grpo_iter_71.pt"),
        model_name="policy",
        api_base="http://localhost:8000/v1",
        phi_backend="vllm",
        recent_trace_steps=4,
    )
    trajectories = [
        {
            "won": True,
            "steps": [
                {"policy_prompt_tokens": 10, "policy_prompt_token_calls": 1},
                {"policy_prompt_tokens": 20, "policy_prompt_token_calls": 1},
            ],
        },
        {
            "won": False,
            "steps": [
                {"policy_prompt_tokens": None, "policy_prompt_token_calls": None},
            ],
        },
    ]

    metrics = summarize_metrics(
        trajectories,
        done=[True, True],
        valid_flags=[1.0, 1.0],
        snapped_flags=[0.0, 1.0],
        parse_failed_flags=[0.0, 0.0],
        task_wins=defaultdict(list),
        view_action_counts=Counter(),
        args=args,
        elapsed=1.0,
    )

    assert metrics["success_rate"] == pytest.approx(0.5)
    assert metrics["policy_prompt_tokens_total"] == pytest.approx(30.0)
    assert metrics["policy_prompt_tokens_step_count"] == 2
    assert metrics["policy_prompt_tokens_per_step_mean"] == pytest.approx(15.0)
    assert metrics["policy_prompt_tokens_per_call_mean"] == pytest.approx(15.0)


def test_checkpoint_range_eval_launcher_defaults_to_71_79():
    script = Path("scripts/run_eval_grpo_checkpoint_range_alfworld.sh").read_text(encoding="utf-8")

    assert 'START_ITER="${START_ITER:-71}"' in script
    assert 'END_ITER="${END_ITER:-79}"' in script
    assert 'VAL_GAMES="${VAL_GAMES:-140}"' in script
    assert "evaluate_grpo_checkpoints_like_train.py" in script
    assert "evaluate_memcompiler_planner_alfworld.py" not in script
    eval_script = Path("scripts/evaluate_grpo_checkpoints_like_train.py").read_text(encoding="utf-8")
    assert "run_rollout_batch" in eval_script
    assert "rollout_summary_metrics" in eval_script
    assert "policy_prompt_tokens_per_step_mean" in eval_script


def test_vlm_view_resolution_defaults_to_672():
    scripts = [
        Path("scripts/train_grpo_planner_alfworld.py"),
        Path("scripts/evaluate_grpo_checkpoints_like_train.py"),
        Path("scripts/evaluate_memcompiler_planner_alfworld.py"),
    ]

    for script_path in scripts:
        script = script_path.read_text(encoding="utf-8")
        assert "--vlm-image-max-side" in script
        assert "default=672" in script
