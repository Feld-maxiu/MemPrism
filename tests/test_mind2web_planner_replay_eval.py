import json
import shutil
import uuid
from pathlib import Path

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

    assert "Recent expert trace:" in prompt
    assert "Previous expert actions:" not in prompt
    assert "this trace is not rendered into the attached image" not in prompt
    assert "Attached image:" not in prompt
    assert "planner-selected optical view" not in prompt
    assert "Step 0:" in prompt
    assert "Step 1:" in prompt
    assert 'expert_action: TYPE: Search flights -> "Boston"' in prompt
    assert "next_observation:" not in prompt
    assert '[ref=e1]' in prompt
    assert "planner_view_action:" not in prompt


def test_mind2web_planner_messages_attach_image_without_moving_trace_to_image():
    from scripts.evaluate_memcompiler_planner_mind2web import build_task_messages

    prompt = "Recent expert trace:\nStep 0"
    messages = build_task_messages(prompt, "abc123")

    assert messages[0]["role"] == "system"
    content = messages[1]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": f"<image>\n{prompt}"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == "data:image/png;base64,abc123"


def test_mind2web_planner_expert_action_strips_action_repr_suffix():
    from scripts.evaluate_memcompiler_planner_mind2web import _expert_action_for_step

    task = {
        "action_reprs": [
            "[div] New York City, NY -> CLICK",
            "[textbox] Where -> TYPE: New York",
        ]
    }

    assert _expert_action_for_step(task, 0, {"op": "CLICK", "value": None}) == "[div] New York City, NY"
    assert _expert_action_for_step(task, 1, {"op": "TYPE", "value": "New York"}) == "[textbox] Where"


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
