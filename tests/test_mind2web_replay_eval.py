import json
import shutil
import uuid
from pathlib import Path

import pandas as pd
import pytest


def _case_root(case_name: str) -> Path:
    base = Path.cwd() / "tmp_test_mind2web"
    base.mkdir(parents=True, exist_ok=True)
    root = base / f"{case_name}_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_two_step_task():
    return {
        "annotation_id": "episode-1",
        "website": "example",
        "domain": "travel",
        "subdomain": "www",
        "confirmed_task": "Search for flights to Boston and submit the form",
        "action_reprs": [
            'TYPE: Search flights -> "Boston"',
            'CLICK: Submit',
        ],
        "actions": [
            {
                "action_uid": "step-1",
                "cleaned_html": '<html><body><input backend_node_id="10" type="search" placeholder="Search flights" /></body></html>',
                "raw_html": '<html><body><input backend_node_id="10" type="search" placeholder="Search flights" /></body></html>',
                "operation": {"op": "TYPE", "value": "Boston"},
                "pos_candidates": [
                    {
                        "backend_node_id": "10",
                        "tag": "input",
                        "attributes": json.dumps({"placeholder": "Search flights", "type": "search"}),
                        "is_original_target": True,
                    }
                ],
                "neg_candidates": [],
            },
            {
                "action_uid": "step-2",
                "cleaned_html": '<html><body><button backend_node_id="20">Submit</button></body></html>',
                "raw_html": '<html><body><button backend_node_id="20">Submit</button></body></html>',
                "operation": {"op": "CLICK", "value": None},
                "pos_candidates": [
                    {
                        "backend_node_id": "20",
                        "tag": "button",
                        "attributes": json.dumps({"text": "Submit"}),
                        "is_original_target": True,
                    }
                ],
                "neg_candidates": [],
            },
        ],
    }


def _prepare_index(root: Path) -> Path:
    from agent_system.environments.env_package.mind2web.data import build_index_records, write_index_parquet

    task_path = root / "data" / "test_task" / "test_task_0.json"
    _write_json(task_path, [_make_two_step_task()])
    parquet_path = root / "prepared.parquet"
    write_index_parquet(build_index_records(root, splits=["test_task"]), parquet_path)
    return parquet_path


def test_parse_model_action_accepts_tagged_and_bare_json():
    from agent_system.environments.env_package.mind2web.replay_env import parse_model_action

    tagged = parse_model_action(
        '<think>search first</think><action>{"op":"type","ref":"E1","value":"Boston"}</action>'
    )
    bare = parse_model_action('{"op":"CLICK","ref":"e2","value":null}')

    assert tagged == {"op": "TYPE", "ref": "e1", "value": "Boston"}
    assert bare == {"op": "CLICK", "ref": "e2", "value": None}


def test_parse_model_action_accepts_action_prefix_json():
    from agent_system.environments.env_package.mind2web.replay_env import parse_model_action

    inline = parse_model_action('Reasoning text.\n\nAction: CLICK {"ref":"e12"}')
    multiline = parse_model_action('Action: CLICK\n{"ref":"e318","value":null}')

    assert inline == {"op": "CLICK", "ref": "e12", "value": None}
    assert multiline == {"op": "CLICK", "ref": "e318", "value": None}


def test_parse_model_action_rejects_unknown_op_and_bad_ref():
    from agent_system.environments.env_package.mind2web.replay_env import parse_model_action

    assert parse_model_action('<action>{"op":"HOVER","ref":"e2"}</action>') is None
    assert parse_model_action('<action>{"op":"CLICK","ref":"button-2"}</action>') is None


def test_replay_env_advances_on_correct_action_and_tracks_metrics():
    from agent_system.environments.env_package.mind2web.replay_env import Mind2WebReplayEnv

    case_root = _case_root("replay_success")
    try:
        parquet_path = _prepare_index(case_root)
        records = pd.read_parquet(parquet_path).to_dict(orient="records")
        env = Mind2WebReplayEnv(case_root, records, history_length=2)

        observation, info = env.reset(index=0)
        assert '[ref=e1]' in observation
        assert '<html>' not in observation
        assert info["gold_action"]["op"] == "TYPE"

        next_observation, reward, done, step_info = env.step({"op": "TYPE", "ref": "e1", "value": "Boston"})
        assert reward == 1.0
        assert done is False
        assert step_info["num_correct_steps"] == 1
        assert '[ref=e1]' in next_observation

        final_observation, reward, done, step_info = env.step({"op": "CLICK", "ref": "e1", "value": None})
        assert final_observation == ""
        assert reward == 1.0
        assert done is True
        assert step_info["won"] is True
        assert step_info["num_correct_steps"] == 2
        assert step_info["total_steps"] == 2
        assert step_info["action_accuracy"] == 1.0
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_replay_env_builds_brief_action_only_history():
    from agent_system.environments.env_package.mind2web.replay_env import Mind2WebReplayEnv

    case_root = _case_root("replay_brief_history")
    try:
        parquet_path = _prepare_index(case_root)
        records = pd.read_parquet(parquet_path).to_dict(orient="records")
        env = Mind2WebReplayEnv(case_root, records, history_length=2)

        env.reset(index=0)
        env.step({"op": "TYPE", "ref": "e1", "value": "Boston"})
        prompt = env.build_prompt()

        assert "Observation 1:" not in prompt
        assert 'placeholder="Search flights"' not in prompt
        assert 'TYPE: Search flights -> "Boston"' in prompt
        assert '"op": "TYPE"' not in prompt
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_replay_env_continues_with_next_offline_snapshot_on_wrong_action():
    from agent_system.environments.env_package.mind2web.replay_env import Mind2WebReplayEnv

    case_root = _case_root("replay_failure")
    try:
        parquet_path = _prepare_index(case_root)
        records = pd.read_parquet(parquet_path).to_dict(orient="records")
        env = Mind2WebReplayEnv(case_root, records, history_length=2)
        env.reset(index=0)

        next_observation, reward, done, step_info = env.step({"op": "CLICK", "ref": "e1", "value": None})

        assert next_observation == '- button "Submit" [ref=e1]'
        assert reward == 0.0
        assert done is False
        assert step_info["won"] is False
        assert step_info["num_correct_steps"] == 0
        assert step_info["action_accuracy"] == 0.0

        final_observation, reward, done, step_info = env.step({"op": "CLICK", "ref": "e1", "value": None})

        assert final_observation == ""
        assert reward == 1.0
        assert done is True
        assert step_info["won"] is False
        assert step_info["num_correct_steps"] == 1
        assert step_info["action_accuracy"] == 0.5
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_run_evaluation_writes_metrics_and_compact_step_logs():
    from scripts.evaluate_qwen_mind2web import run_evaluation

    class MockClient:
        api_base = "http://mock"
        model_name = "mock-qwen"

        def __init__(self):
            self._responses = [
                '<think>type</think><action>{"op":"TYPE","ref":"e1","value":"Boston"}</action>',
                '<think>click</think><action>{"op":"CLICK","ref":"e1","value":null}</action>',
            ]

        def chat(self, messages, temperature=0.0, max_tokens=256):
            del messages, temperature, max_tokens
            content = self._responses.pop(0)
            return {"choices": [{"message": {"content": content}}]}

    case_root = _case_root("eval_outputs")
    try:
        parquet_path = _prepare_index(case_root)
        output_dir = case_root / "results"

        report = run_evaluation(
            mind2web_data=case_root,
            index_parquet=parquet_path,
            client=MockClient(),
            output_dir=output_dir,
            history_length=2,
        )

        assert report["overall"]["episodes"] == 1
        assert report["overall"]["success_rate"] == 1.0
        assert report["overall"]["action_accuracy"] == 1.0
        assert (output_dir / "metrics.json").exists()
        assert (output_dir / "episodes.jsonl").exists()
        assert (output_dir / "steps.jsonl").exists()

        steps = [
            json.loads(line)
            for line in (output_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(steps) == 2
        assert "[ref=e1]" in steps[0]["observation"]
        assert "<html>" not in steps[0]["observation"]
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_run_evaluation_fails_fast_when_model_api_returns_empty_response():
    from scripts.evaluate_qwen_mind2web import run_evaluation

    class UnavailableClient:
        api_base = "http://localhost:8000/v1"
        model_name = "mock-qwen"

        def chat(self, messages, temperature=0.0, max_tokens=256):
            del messages, temperature, max_tokens
            return {}

    case_root = _case_root("eval_api_unavailable")
    try:
        parquet_path = _prepare_index(case_root)
        output_dir = case_root / "results"

        with pytest.raises(RuntimeError, match="Model API request failed"):
            run_evaluation(
                mind2web_data=case_root,
                index_parquet=parquet_path,
                client=UnavailableClient(),
                output_dir=output_dir,
                history_length=2,
            )
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_run_evaluation_surfaces_model_api_error_details():
    from scripts.evaluate_qwen_mind2web import run_evaluation

    class ErrorClient:
        api_base = "http://localhost:8000/v1"
        model_name = "Qwen2.5-VL-7B-Instruct"

        def chat(self, messages, temperature=0.0, max_tokens=256):
            del messages, temperature, max_tokens
            return {
                "error": {
                    "message": (
                        "This model's maximum context length is 8192 tokens. "
                        "However, your request has 12196 input tokens."
                    ),
                    "type": "BadRequestError",
                    "code": 400,
                }
            }

    case_root = _case_root("eval_api_error_detail")
    try:
        parquet_path = _prepare_index(case_root)
        output_dir = case_root / "results"

        with pytest.raises(RuntimeError, match="maximum context length is 8192"):
            run_evaluation(
                mind2web_data=case_root,
                index_parquet=parquet_path,
                client=ErrorClient(),
                output_dir=output_dir,
                history_length=2,
            )
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_run_evaluation_stops_before_api_call_when_context_budget_is_exhausted():
    from scripts.evaluate_qwen_mind2web import run_evaluation

    class NeverCalledClient:
        api_base = "http://localhost:8000/v1"
        model_name = "mock-qwen"

        def __init__(self):
            self.calls = 0

        def chat(self, messages, temperature=0.0, max_tokens=256):
            del messages, temperature, max_tokens
            self.calls += 1
            raise AssertionError("chat() should not be called when context budget is exhausted")

    case_root = _case_root("eval_context_budget_exhausted")
    try:
        parquet_path = _prepare_index(case_root)
        output_dir = case_root / "results"
        client = NeverCalledClient()

        report = run_evaluation(
            mind2web_data=case_root,
            index_parquet=parquet_path,
            client=client,
            output_dir=output_dir,
            history_length=2,
            max_context_length=128,
            token_counter=lambda messages: 256,
        )

        assert client.calls == 0
        assert report["overall"]["episodes"] == 1
        assert report["overall"]["success_rate"] == 0.0

        steps = [
            json.loads(line)
            for line in (output_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(steps) == 1
        assert steps[0]["terminated_before_generation"] is True
        assert steps[0]["termination_reason"] == "context_budget_exhausted"
        assert steps[0]["input_tokens"] == 256
        assert steps[0]["remaining_context_budget"] == -128
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_run_evaluation_caps_generation_tokens_to_remaining_context_budget():
    from scripts.evaluate_qwen_mind2web import run_evaluation

    class CapturingClient:
        api_base = "http://localhost:8000/v1"
        model_name = "mock-qwen"

        def __init__(self):
            self.max_tokens_seen = []
            self._responses = [
                '<action>{"op":"TYPE","ref":"e1","value":"Boston"}</action>',
                '<action>{"op":"CLICK","ref":"e1","value":null}</action>',
            ]

        def chat(self, messages, temperature=0.0, max_tokens=256):
            del messages, temperature
            self.max_tokens_seen.append(max_tokens)
            return {"choices": [{"message": {"content": self._responses.pop(0)}}]}

    case_root = _case_root("eval_generation_budget_cap")
    try:
        parquet_path = _prepare_index(case_root)
        output_dir = case_root / "results"
        client = CapturingClient()

        report = run_evaluation(
            mind2web_data=case_root,
            index_parquet=parquet_path,
            client=client,
            output_dir=output_dir,
            history_length=2,
            max_context_length=12,
            max_tokens=256,
            token_counter=lambda messages: 9,
        )

        assert report["overall"]["success_rate"] == 1.0
        assert client.max_tokens_seen == [3, 3]
    finally:
        shutil.rmtree(case_root, ignore_errors=True)
