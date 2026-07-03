import json
import shutil
import sys
import uuid
from pathlib import Path

import pytest
from PIL import Image


def _case_root(case_name: str) -> Path:
    base = Path.cwd() / "tmp_test_mind2web"
    base.mkdir(parents=True, exist_ok=True)
    root = base / f"{case_name}_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def test_mind2web_planner_prompt_keeps_recent_trace_in_text():
    from scripts.evaluate_memcompiler_planner_mind2web import build_task_prompt_text

    prompt = build_task_prompt_text(
        goal="Book a flight to Boston",
        observation='- textbox "Search flights" [ref=e1]',
        html_field="cleaned_html",
        step_idx=2,
        expert_history=[
            {
                "step_idx": 0,
                "observation": '- button "Menu" [ref=e1]',
                "expert_action": "CLICK: Menu",
                "result": '- textbox "Search flights" [ref=e1]',
            },
            {
                "step_idx": 1,
                "observation": '- textbox "Search flights" [ref=e1]',
                "expert_action": 'TYPE: Search flights -> "Boston"',
                "result": '- button "Submit" [ref=e1]',
            },
        ],
        history_length=4,
        recent_trace_steps=2,
        view_action={
            "tau": "TemporalTrace",
            "window": "recent_short",
            "filter": "all",
            "gamma": "medium",
        },
    )

    assert "Recent expert trace (text only" in prompt
    assert "this trace is not rendered into the attached image" in prompt
    assert "It does not contain a RecentTrace panel" in prompt
    assert "Step 0:" in prompt
    assert "Step 1:" in prompt
    assert 'expert_action: TYPE: Search flights -> "Boston"' in prompt
    assert '[ref=e1]' in prompt


def test_mind2web_planner_messages_attach_image_without_moving_trace_to_image():
    from scripts.evaluate_memcompiler_planner_mind2web import build_task_messages

    prompt = "Recent expert trace (text only; this trace is not rendered into the attached image):\nStep 0"
    messages = build_task_messages(prompt, "abc123")

    assert messages[0]["role"] == "system"
    content = messages[1]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": prompt}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == "data:image/png;base64,abc123"


def test_mind2web_planner_metrics_include_step_action_accuracy():
    from scripts.evaluate_memcompiler_planner_mind2web import _metrics

    episodes = [
        {"won": False, "action_accuracy": 0.5, "total_steps": 2},
        {"won": True, "action_accuracy": 1.0, "total_steps": 2},
    ]
    steps = [
        {"is_correct": True, "parse_failed": False, "invalid_ref": False},
        {"is_correct": False, "parse_failed": True, "invalid_ref": False},
        {"is_correct": True, "parse_failed": False, "invalid_ref": False},
        {"is_correct": True, "parse_failed": False, "invalid_ref": True},
    ]

    metrics = _metrics(episodes, steps)

    assert metrics["success_rate"] == 0.5
    assert metrics["action_accuracy"] == 0.75
    assert metrics["episode_action_accuracy"] == 0.75
    assert metrics["parse_failed_rate"] == 0.25
    assert metrics["invalid_ref_rate"] == 0.25


def test_save_view_image_writes_only_planner_view_png():
    from scripts.evaluate_memcompiler_planner_mind2web import save_view_image

    case_root = _case_root("planner_view_save")
    try:
        image = Image.new("RGB", (24, 16), "white")
        path = save_view_image(case_root, "traj/with spaces", 3, image, save_every=1)

        saved = Path(path)
        assert saved.exists()
        assert saved.name == "step_003.png"
        assert saved.parent.name == "traj_with_spaces"
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_mind2web_planner_has_no_legacy_rule_stream_switch(monkeypatch):
    from scripts.evaluate_memcompiler_planner_mind2web import parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_memcompiler_planner_mind2web.py",
            "--mind2web-data",
            "/tmp/mind2web",
            "--index-parquet",
            "/tmp/index.parquet",
            "--planner-checkpoint",
            "/tmp/planner.pt",
            "--output-dir",
            "/tmp/out",
        ],
    )

    args = parse_args()

    assert args.phi_backend == "vllm"
    assert not hasattr(args, "planner_stream_annotator")


def test_mind2web_stepb_feature_stream_uses_phi_structured_events():
    from agent_system.event_stream.events import OutcomeType, StateDiff, StructuredEvent
    from scripts.generate_mind2web_teacher_actions import build_feature_event_stream

    def fake_phi(raw):
        return StructuredEvent(
            time=0.0,
            entity="zip",
            act_type="type",
            outcome_type=OutcomeType.STATE_UPDATE,
            delta_s=[StateDiff(key="field_value", new_value="60602")],
            tags=[],
        )

    stream = build_feature_event_stream(
        [
            {
                "step_idx": 0,
                "observation_summary": {"schema": "test", "focus_label": "zip"},
                "outcome_summary": {"executed_op": "TYPE", "executed_value": "60602"},
                "expert_action": {"action_type": "type", "target": "input zip", "value": "60602"},
            }
        ],
        annotator=fake_phi,
    )

    _, structured = stream.get_env_stream(0)

    assert structured[0].entity == "zip"
    assert structured[0].act_type == "type"
    assert structured[0].outcome_type == OutcomeType.STATE_UPDATE
    assert [(delta.key, delta.new_value) for delta in structured[0].delta_s] == [("field_value", "60602")]


def test_mind2web_eval_expert_event_result_contains_next_summary_delta():
    from scripts.evaluate_memcompiler_planner_mind2web import _append_expert_event
    from agent_system.event_stream.event_stream import EventStream

    captured = []

    def fake_phi(raw):
        captured.append(raw)
        from agent_system.event_stream.events import OutcomeType, StateDiff, StructuredEvent

        return StructuredEvent(
            time=0.0,
            entity="site_menu",
            act_type="click",
            outcome_type=OutcomeType.STATE_UPDATE,
            delta_s=[StateDiff(key="overlay_state", new_value="open")],
            tags=[],
        )

    stream = EventStream(batch_size=1)
    _append_expert_event(
        stream,
        step_idx=0,
        observation='- button "Menu" [ref=e1]',
        expert_action='{"action_type":"click","target":"button Menu","value":null}',
        result='- link "Find Us" [ref=e1]',
        annotator=fake_phi,
    )

    result_payload = json.loads(captured[0].y_t)

    assert result_payload["next_summary"]["focus_label"] == "Find Us"
    assert "summary_delta" in result_payload


def test_mind2web_eval_phi_failure_is_not_silent():
    from agent_system.event_stream.annotator import EventAnnotator
    from agent_system.event_stream.event_stream import EventStream
    from scripts.evaluate_memcompiler_planner_mind2web import _append_expert_event

    def broken_phi(_prompt):
        raise RuntimeError("phi server down")

    annotator = EventAnnotator(
        model_fn=broken_phi,
        model_first=True,
        model_input="prompt",
        prompt_profile="mind2web",
    )

    with pytest.raises(RuntimeError, match="phi annotation failed"):
        _append_expert_event(
            EventStream(batch_size=1),
            step_idx=0,
            observation='- button "Menu" [ref=e1]',
            expert_action='{"action_type":"click","target":"button Menu","value":null}',
            result='- link "Find Us" [ref=e1]',
            annotator=annotator,
        )


def test_mind2web_planner_expert_action_uses_prepare_canonical_json():
    from scripts.evaluate_memcompiler_planner_mind2web import _expert_action_for_step

    task = {
        "action_reprs": ["[svg] -> CLICK"],
        "actions": [
            {
                "operation": {"op": "CLICK", "value": None},
                "pos_candidates": [
                    {
                        "backend_node_id": "42",
                        "tag": "button",
                        "attributes": json.dumps({"aria-label": "Close"}),
                    }
                ],
            }
        ],
    }

    text = _expert_action_for_step(task, 0, {"op": "CLICK", "value": None})
    payload = json.loads(text)

    assert payload["action_type"] == "click"
    assert payload["value"] is None
    assert "button" in payload["target"]
    assert "Close" in payload["target"]
    assert "42" in payload["target"]
    assert "[svg]" not in text
