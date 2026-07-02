import argparse
import json
import shutil
import sys
import uuid
from pathlib import Path

import pytest


def _case_root(case_name: str) -> Path:
    base = Path.cwd() / "tmp_test_mind2web"
    base.mkdir(parents=True, exist_ok=True)
    root = base / f"{case_name}_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def test_load_reference_policies_supports_mind2web_ot_at_yt_and_instruction():
    pytest.importorskip("torch")
    from scripts.preprocess_training_data import load_reference_policies

    case_root = _case_root("mind2web_reference_lookup")
    try:
        path = case_root / "mind2web_reference.jsonl"
        payload = {
            "trajectory_id": "traj-1",
            "instruction": "Search for flights to Boston",
            "steps": [
                {
                    "o_t": '{"page":"search"}',
                    "a_t": '{"action_type":"type","target":"search","value":"Boston"}',
                    "y_t": '{"status":"typed"}',
                }
            ],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

        lookup = load_reference_policies([path])

        assert lookup[("traj-1", 0)] == {
            "observation": '{"page":"search"}',
            "goal": "Search for flights to Boston",
            "action": '{"action_type":"type","target":"search","value":"Boston"}',
            "result": '{"status":"typed"}',
        }
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_build_distill_record_offline_reference_only_rejects_missing_reference(monkeypatch):
    pytest.importorskip("torch")
    import scripts.generate_memcompiler_distill_data as mod

    def _unexpected_reference_policy(*args, **kwargs):
        raise AssertionError("offline-reference-only should never call reference policy")

    monkeypatch.setattr(mod, "call_reference_policy", _unexpected_reference_policy)
    monkeypatch.setattr(mod, "call_view_teacher", lambda *args, **kwargs: mod.uniform_teacher_distribution()[:3])

    args = argparse.Namespace(
        offline_reference_only=True,
        prefer_existing_reference=True,
        mock=True,
        top_k=3,
        output=Path("mind2web_distill.pt"),
        window_summary_channel="legacy",
        keep_text=False,
        temperature=0.0,
        teacher_temperature=0.0,
    )

    decision = {
        "sample_id": "traj-1:0",
        "trajectory_id": "traj-1",
        "step_idx": 0,
        "observation": '{"page":"search"}',
        "goal": "Search for flights to Boston",
        "events": [],
        "reference_next_action": None,
    }

    with pytest.raises(ValueError, match="reference_next_action"):
        mod.build_distill_record(
            decision=decision,
            client=None,
            target_vlm_spec={"model": "target_vlm", "frozen": True},
            args=args,
        )


def test_generate_mind2web_teacher_actions_defaults_to_action_frequency(monkeypatch):
    import scripts.generate_mind2web_teacher_actions as mod

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_mind2web_teacher_actions.py",
            "--input",
            "mind2web.jsonl",
            "--output",
            "mind2web.pt",
        ],
    )

    args = mod.parse_args()

    assert args.window_summary_channel == "action_frequency"


def test_run_mind2web_distill_pipeline_supports_preprocess_and_offline_reference(monkeypatch):
    import scripts.run_mind2web_distill_pipeline as mod

    calls = []

    def _capture(command, title):
        calls.append((title, command))

    monkeypatch.setattr(mod, "run_command", _capture)
    case_root = _case_root("mind2web_pipeline")
    try:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_mind2web_distill_pipeline.py",
                "--mind2web-data",
                str(case_root / "Mind2Web_ms"),
                "--step",
                "prepare+B+preprocess",
                "--trajectory-out",
                str(case_root / "reference.jsonl"),
                "--distill-out",
                str(case_root / "mind2web_distill_records.pt"),
                "--distill-jsonl",
                str(case_root / "mind2web_distill_records.jsonl"),
                "--preprocessed-output-dir",
                str(case_root / "preprocessed"),
                "--preprocess-prefix",
                "mind2web_train",
            ],
        )

        assert mod.main() == 0

        assert [title for title, _ in calls] == [
            "Prepare Mind2Web offline human trajectories as MemCompiler reference JSONL",
            "Step B: DeepSeek action-conditioned teacher view generation on Mind2Web offline trajectories",
            "Preprocess Mind2Web Step B records into canonical planner training tensors",
        ]

        _, distill_cmd = calls[1]
        assert distill_cmd[:2] == [sys.executable, "scripts/generate_mind2web_teacher_actions.py"]
        assert "--preset" in distill_cmd
        assert "deepseek" in distill_cmd
        assert "--offline-reference-only" in distill_cmd
        assert "--use-trajectory-actions-as-reference" not in distill_cmd
        assert "--window-summary-channel" in distill_cmd
        assert "action_frequency" in distill_cmd

        _, preprocess_cmd = calls[2]
        assert preprocess_cmd[:2] == [sys.executable, "scripts/preprocess_training_data.py"]
        assert "--no-dpo" in preprocess_cmd
        assert "--dataset-name" in preprocess_cmd
        assert "mind2web" in preprocess_cmd
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_run_mind2web_planner_sft_script_contains_full_offline_pipeline_contract():
    script_path = Path("scripts/run_mind2web_planner_sft.sh")
    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")

    expected_snippets = [
        'MIND2WEB_DATA="${MIND2WEB_DATA:-/home/Administrator/.cache/Mind2Web_ms}"',
        'TRAIN_NPROC="${TRAIN_NPROC:-4}"',
        'python "${REPO_ROOT}/scripts/run_mind2web_distill_pipeline.py"',
        '--step "${PIPELINE_STEP}"',
        'TEACHER_PRESET="${TEACHER_PRESET:-deepseek}"',
        '--teacher-preset "${TEACHER_PRESET}"',
        'WINDOW_SUMMARY_CHANNEL="${WINDOW_SUMMARY_CHANNEL:-action_frequency}"',
        '--window-summary-channel "${WINDOW_SUMMARY_CHANNEL}"',
        "--no-dpo",
        'torchrun --standalone --nproc_per_node="${TRAIN_NPROC}"',
        'python "${REPO_ROOT}/scripts/train_memcompiler_view_planner.py"',
        '--stage "d1"',
        '--feature-mode "encoder"',
    ]

    for snippet in expected_snippets:
        assert snippet in content


def test_build_mind2web_teacher_payload_includes_current_reference_and_prior_expert_actions():
    import scripts.generate_mind2web_teacher_actions as mod

    traj = {
        "trajectory_id": "traj-1",
        "goal": "Search for flights to Boston",
        "steps": [
            {
                "o_t": '{"page":"search"}',
                "a_t": '{"action_type":"type","target":"search","value":"Boston"}',
                "y_t": '{"status":"typed"}',
                "reference_next_action": {"action_type": "type", "target": "search", "value": "Boston"},
                "metadata": {"human_action_repr": 'TYPE: Search -> "Boston"'},
            },
            {
                "o_t": '{"page":"results"}',
                "a_t": '{"action_type":"click","target":"submit","value":null}',
                "y_t": '{"status":"submitted"}',
                "reference_next_action": {"action_type": "click", "target": "submit", "value": None},
                "metadata": {"human_action_repr": "CLICK: Submit"},
            },
        ],
    }

    payload = mod.build_mind2web_teacher_payload(traj, step_idx=1)

    assert payload["observation"] == '{"page":"results"}'
    assert payload["goal"] == "Search for flights to Boston"
    assert payload["reference_next_action"] == {"action_type": "click", "target": "submit", "value": None}
    assert payload["prior_expert_actions"] == [
        {"step_idx": 0, "expert_action": {"action_type": "type", "target": "search", "value": "Boston"}}
    ]
    assert payload["prior_events"][0]["expert_action"] == {"action_type": "type", "target": "search", "value": "Boston"}


def test_build_teacher_record_handles_prior_events_global_stats_schema(monkeypatch):
    pytest.importorskip("torch")
    import scripts.generate_mind2web_teacher_actions as mod
    from agent_system.view_planner.training.teacher import uniform_teacher_distribution

    monkeypatch.setattr(mod, "call_view_teacher", lambda *args, **kwargs: uniform_teacher_distribution()[:3])

    payload = {
        "sample_id": "traj-1:1",
        "trajectory_id": "traj-1",
        "step_idx": 1,
        "observation": '{"page":"results"}',
        "goal": "Search for flights to Boston",
        "prior_events": [
            {
                "step_idx": 0,
                "o_t": '{"page":"search"}',
                "a_t": '{"action_type":"type","target":"search","value":"Boston"}',
                "y_t": '{"status":"typed"}',
                "expert_action": {"action_type": "type", "target": "search", "value": "Boston"},
            }
        ],
        "prior_expert_actions": [
            {"step_idx": 0, "expert_action": {"action_type": "type", "target": "search", "value": "Boston"}}
        ],
        "reference_next_action": {"action_type": "click", "target": "submit", "value": None},
    }
    args = argparse.Namespace(
        offline_reference_only=True,
        top_k=3,
        output=Path("mind2web_distill.pt"),
        window_summary_channel="legacy",
        keep_text=False,
    )

    record = mod.build_teacher_record(
        payload=payload,
        client=None,
        target_vlm_spec={"model": "target_vlm", "frozen": True},
        args=args,
    )

    assert record["sample_id"] == "traj-1:1"
    assert record["global_stats"].numel() == 5
