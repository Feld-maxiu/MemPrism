import json
import re
from pathlib import Path

import pytest

from agent_system.environments.env_package.eb_alfred.planner import VLMPlanner


CONFIG_DIR = (
    Path(__file__).resolve().parents[1]
    / "agent_system/environments/env_package/eb_alfred/config"
)


def _examples(name):
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))


def _output_actions(examples):
    actions = []
    for example in examples:
        match = re.findall(r"<action>\s*(.+?)\s*</action>", example, re.DOTALL)
        assert len(match) == 1
        assert example.count("<think>") == 1
        assert example.count("</think>") == 1
        assert "action_id" not in example
        assert "executable_plan" not in example
        actions.append(match[0])
    return actions


def test_regular_examples_are_diverse_single_step_benchmark_actions():
    examples = _examples("alfred_examples.json")
    assert len(examples) == 10
    assert _output_actions(examples) == [
        "find a AlarmClock",
        "pick up the CreditCard",
        "turn on the FloorLamp",
        "put down the object in hand",
        "slice the Tomato",
        "open the Cabinet",
        "close the Microwave",
        "close the Cabinet",
        "turn on the Faucet",
        "pick up the Box",
    ]


def test_long_horizon_examples_are_ten_compatible_single_step_examples():
    examples = _examples("alfred_long_horizon_examples.json")
    assert len(examples) == 10
    assert _output_actions(examples) == [
        "turn on the Microwave",
        "turn off the Microwave",
        "open the Fridge",
        "pick up the Potato",
        "slice the Tomato",
        "close the Fridge",
        "put down the object in hand",
        "find a AlarmClock",
        "open the Cabinet",
        "pick up the CreditCard",
    ]


def _planner(captured_images):
    planner = VLMPlanner.__new__(VLMPlanner)
    planner.obs_key = "head_rgb"
    planner.episode_act_feedback = []
    planner.last_unrecognized_action = None
    planner.model_type = "remote"
    planner.model_name = "Qwen2.5-VL-7B-Instruct"
    planner.language_only = False
    planner.chat_history = False
    planner.episode_messages = []
    planner.actions = ["find a Mug"]
    planner.planner_steps = 0
    planner.process_prompt = lambda *args, **kwargs: "prompt"
    planner.get_message = lambda image, prompt, messages=None: (
        captured_images.append(image)
        or [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    )
    planner.model = type(
        "Model", (), {"respond": lambda self, messages: (
            "<think>Locate the mug.</think><action>find a Mug</action>"
        )}
    )()
    planner.json_to_action = lambda output: 0
    return planner


@pytest.mark.parametrize(
    "observation, expected",
    [
        ("/tmp/current.png", "/tmp/current.png"),
        ({"image_path": "/tmp/new.png", "observation_text": "visible mug"},
         "/tmp/new.png"),
        ({"head_rgb": "/tmp/legacy.png"}, "/tmp/legacy.png"),
    ],
)
def test_vlm_planner_accepts_supported_observation_inputs(observation, expected):
    captured = []
    action, _ = _planner(captured).act(observation, "Find the mug")
    assert action == 0
    assert captured == [expected]


