import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from agent_system.environments.env_package.eb_alfred.config.system_prompts import (
    alfred_system_prompt,
)
from agent_system.environments.env_package.eb_alfred.planner import (
    MemCompilerVLMPlanner,
    VLMPlanner,
)
from agent_system.event_stream.annotator import EventAnnotator
from agent_system.event_stream.event_stream import EventStream
from agent_system.event_stream.events import OutcomeType, RawEvent, StateDiff, StructuredEvent


CANONICAL_PUT_DOWN = "put down the object in hand"


def _planner(actions):
    planner = VLMPlanner.__new__(VLMPlanner)
    planner.actions = actions
    planner._parse_error_streak = 0
    planner.last_unrecognized_action = None
    return planner


def test_alfred_prompt_uses_compact_canonical_action_rule():
    assert "## Action Descriptions and Validity Rules" not in alfred_system_prompt
    assert "Parameterized by the name" not in alfred_system_prompt
    assert "use exactly 'put down the object in hand'" in alfred_system_prompt


def test_put_down_object_name_maps_to_canonical_action():
    planner = _planner(["find a Sink", CANONICAL_PUT_DOWN])

    action = planner.language_to_action("<action>put down the Ladle</action>")

    assert action == 1
    assert planner._parse_error_streak == 0


def test_put_down_receptacle_suffix_and_whitespace_map_to_canonical_action():
    planner = _planner(["find a Sink", CANONICAL_PUT_DOWN])

    action = planner.language_to_action(
        "<action> Put   Down the Ladle in the SinkBasin </action>"
    )

    assert action == 1


def test_put_down_is_not_invented_when_canonical_action_is_unavailable():
    planner = _planner(["find a Sink"])

    action = planner.language_to_action("<action>put down the Ladle</action>")

    assert action == -1
    assert planner.last_unrecognized_action == "put down the Ladle"


def test_drop_and_missing_action_tags_remain_invalid():
    planner = _planner([CANONICAL_PUT_DOWN, "drop the object in hand"])

    assert planner.language_to_action("<action>drop the Ladle</action>") == -1
    assert planner.language_to_action("put down the Ladle") == -1


def test_phi_prompt_uses_schema_examples_and_post_action_contract():
    captured = {"calls": 0}

    def call_phi(images, prompt):
        captured["calls"] += 1
        captured["images"] = images
        captured["prompt"] = prompt
        return json.dumps({
            "entity": "ladle",
            "act_type": "pick up",
            "delta_s": [
                {"key": "held_object", "new_value": "ladle"},
                {"key": "ladle", "new_value": "be held"},
            ],
        })

    annotator = EventAnnotator(
        multimodal_model_fn=call_phi,
        model_first=True,
    )
    annotator.set_delta_key_history({"held_object"})
    raw = RawEvent(
        o_t={
            "text": "Visible objects: Ladle. Held objects: none.",
            "image": Image.new("RGB", (16, 12), "blue"),
        },
        a_t="pick up the Ladle",
        y_t="Visible objects: none. Held objects: Ladle (held).",
        m_t={
            "multimodal": True,
            "dataset": "eb_alfred",
            "last_action_success": 1,
            "env_feedback": "Action succeeded.",
        },
    )

    prompt = annotator._build_multimodal_prompt(raw)

    assert "POST-ACTION camera observation" in prompt
    assert "Extract only observable state changes" in prompt
    assert "without markdown fences" in prompt
    assert "Do not output entities, bounding boxes" in prompt
    assert "bbox_2d" not in prompt
    assert "absolute pixels" not in prompt
    assert "grounding" not in prompt.lower()
    assert "Text-only example" not in prompt
    assert "Example 1:" in prompt
    assert "Example 2:" in prompt
    assert "Example 3:" in prompt
    assert "Example 4:" in prompt
    assert "Example 5:" in prompt
    assert prompt.count("Output:\n{\n") == 5
    assert 'Output:\n{\n  "entity": "ladle"' in prompt
    assert 'Output:\n{\n  "entity": "sink"' in prompt
    assert '"x1"' not in prompt
    assert '"y1"' not in prompt
    assert '"..."' not in prompt
    assert "first attached image" not in prompt.lower()
    assert "Existing tracked delta keys: held_object\n\nRules:" in prompt
    assert "CURRENT environment feedback: Action succeeded." in prompt
    assert "CURRENT last action success: 1" in prompt
    assert "explicitly says the action is invalid/failed" in prompt
    assert "outcome_type" not in prompt
    assert "\n6." not in prompt

    output_blocks = [
        part.split("\n\n", 1)[0]
        for part in prompt.split("Output:\n")[1:]
    ]
    assert len(output_blocks) == 5
    outputs = [json.loads(block) for block in output_blocks]
    assert all(isinstance(output, dict) for output in outputs)
    assert all(set(output) == {"entity", "act_type", "delta_s"} for output in outputs)
    assert [output["act_type"] for output in outputs] == [
        "pick up",
        "put down",
        "find",
        "turn on",
        "pick up",
    ]
    assert outputs[0]["delta_s"] == [
        {"key": "held_object", "new_value": "ladle"},
        {"key": "ladle", "new_value": "be held"},
    ]
    assert outputs[1]["delta_s"] == [
        {"key": "held_object", "new_value": "none"},
        {"key": "ladle", "new_value": "on table"},
    ]
    assert outputs[3]["delta_s"] == [
        {"key": "faucet", "new_value": "on"},
    ]
    assert outputs[4]["delta_s"] == []
    assert "shortest lowercase verb phrase copied from the CURRENT action name" in prompt
    assert "prefer the normalized object entity name as the key" in prompt

    annotator(raw)
    assert captured["calls"] == 1
    assert len(captured["images"]) == 1
    assert captured["images"][0].getpixel((0, 0)) == (0, 0, 255)
    assert captured["prompt"] == prompt


def test_phi_bbox2d_expands_and_rejects_invalid_or_unrelated_boxes():
    response = {
        "entities": [
            {"entity": "Faucet", "bbox_2d": ["10", "20", "30", "40"]},
            {"entity": "Sink", "bbox_2d": [1, 2, 20, 30]},
            {"entity": "Ladle", "bbox_2d": ["10,20", 20, 30, 40]},
            {"entity": "Drawer", "bbox_2d": [40, 20, 10, 50]},
            {"entity": "Bread", "bbox_2d": [0, 0, 101, 60]},
        ]
    }

    boxes, rejections = EventAnnotator._parse_entity_bboxes_with_diagnostics(
        response,
        image_size=(100, 80),
        allowed_entities={"faucet", "ladle", "drawer", "bread"},
    )

    assert len(boxes) == 1
    box = boxes[0]
    assert box.entity == "faucet"
    assert (box.x1, box.y1, box.x2, box.y2) == (10.0, 20.0, 30.0, 20.0)
    assert (box.x3, box.y3, box.x4, box.y4) == (30.0, 40.0, 10.0, 40.0)
    assert any("sink:not_event_related" in item for item in rejections)
    assert any("ladle:bbox_2d_non_numeric" in item for item in rejections)
    assert any("drawer:bbox_2d_degenerate" in item for item in rejections)
    assert any("bread:bbox_2d_out_of_bounds" in item for item in rejections)


def test_phi_bbox_parser_scales_qwen35_normalized_coordinates():
    response = {
        "entities": [
            {"entity": "Faucet", "bbox_2d": [433, 0, 500, 192]},
        ]
    }

    boxes, rejections = EventAnnotator._parse_entity_bboxes_with_diagnostics(
        response,
        image_size=(500, 500),
        allowed_entities={"faucet"},
        coordinate_space="normalized_1000",
    )

    assert rejections == []
    assert len(boxes) == 1
    box = boxes[0]
    assert (box.x1, box.y1, box.x2, box.y2) == (216.5, 0.0, 250.0, 0.0)
    assert (box.x3, box.y3, box.x4, box.y4) == (250.0, 96.0, 216.5, 96.0)
    annotator = EventAnnotator(bbox_coordinate_space="normalized_1000")
    prompt = annotator._build_grounding_prompt(["faucet"], image_size=(500, 500))
    assert "0-to-1000 normalized image scale" in prompt


def test_phi_bbox_parser_keeps_legacy_eight_coordinate_compatibility():
    response = {
        "entities": [{
            "entity": "Ladle_2",
            "x1": 10,
            "y1": 20,
            "x2": 30,
            "y2": 20,
            "x3": 30,
            "y3": 40,
            "x4": 10,
            "y4": 40,
        }]
    }

    boxes = EventAnnotator._parse_entity_bboxes(response)

    assert len(boxes) == 1
    assert boxes[0].entity == "ladle"
    assert boxes[0].x3 == 30.0
    assert boxes[0].y4 == 40.0


def test_phi_uses_action_target_to_validate_entity_and_filter_grounding():
    calls = []

    def call_phi(images, prompt):
        calls.append((images, prompt))
        if "visual grounding annotator" in prompt:
            return json.dumps({
                "entities": [
                    {"entity": "Sink", "bbox_2d": [1, 1, 20, 20]},
                    {"entity": "Faucet", "bbox_2d": [30, 10, 50, 40]},
                ],
            })
        return json.dumps({
            "entity": "sink",
            "act_type": "find",
            "delta_s": [],
        })

    annotator = EventAnnotator(multimodal_model_fn=call_phi, model_first=True)
    raw = RawEvent(
        o_t={
            "text": "Visible objects:\n- Sink (visible)\n- Faucet (visible)",
            "image": Image.new("RGB", (64, 48), "blue"),
        },
        a_t="find a Faucet",
        y_t="Visible objects:\n- Sink (visible)\n- Faucet (visible)",
        m_t={"multimodal": True, "dataset": "eb_alfred"},
    )

    structured = annotator(raw)

    assert len(calls) == 2
    semantic_prompt = calls[0][1]
    grounding_prompt = calls[1][1]
    assert "bbox_2d" not in semantic_prompt
    assert 'Candidate entities from semantic stage: ["faucet"]' in grounding_prompt
    assert "sink" not in grounding_prompt.lower()
    assert "Example" not in grounding_prompt
    assert "bbox_2d must contain exactly four JSON numbers" in grounding_prompt
    assert structured.entity == "faucet"
    assert annotator._last_grounding_candidates == ["faucet"]
    assert [bbox.entity for bbox in structured.entities] == ["faucet"]
    assert any("sink:not_event_related" in item for item in annotator._last_bbox_rejections)


def test_phi_invalid_feedback_clears_delta_but_keeps_entity_grounding():
    calls = []
    semantic_response = json.dumps({
        "entity": "pen",
        "act_type": "pick up",
        "delta_s": [
            {"key": "held_object", "new_value": "none"},
            {"key": "pen", "new_value": "on table"},
        ],
    })

    def call_phi(images, prompt):
        calls.append((images, prompt))
        if "visual grounding annotator" in prompt:
            return json.dumps({
                "entities": [
                    {"entity": "Pen", "bbox_2d": [10, 8, 30, 28]},
                ],
            })
        return semantic_response

    annotator = EventAnnotator(
        multimodal_model_fn=call_phi,
        model_first=True,
    )
    raw = RawEvent(
        o_t={
            "text": (
                "Visible objects:\n- Pen (visible)\n"
                "Held objects:\n- Mug (held)"
            ),
            "image": Image.new("RGB", (64, 48), "blue"),
        },
        a_t="pick up the Pen",
        y_t=(
            "Visible objects:\n- Pen (visible)\n"
            "Held objects:\n- Mug (held)"
        ),
        m_t={
            "multimodal": True,
            "dataset": "eb_alfred",
            "env_feedback": (
                "Last action is invalid. Robot is currently holding Mug"
            ),
        },
    )

    structured = annotator(raw)

    assert len(calls) == 2
    assert (
        "CURRENT environment feedback: Last action is invalid. "
        "Robot is currently holding Mug"
    ) in calls[0][1]
    assert "CURRENT last action success: (not provided)" in calls[0][1]
    assert json.loads(annotator._last_semantic_response)["delta_s"] == [
        {"key": "held_object", "new_value": "none"},
        {"key": "pen", "new_value": "on table"},
    ]
    assert structured.entity == "pen"
    assert structured.act_type == "pick up"
    assert structured.outcome_type == OutcomeType.EXCEPTION
    assert structured.delta_s == []
    assert annotator._last_grounding_candidates == ["pen"]
    assert [bbox.entity for bbox in structured.entities] == ["pen"]


def test_phi_success_feedback_preserves_model_delta():
    calls = []

    def call_phi(images, prompt):
        calls.append((images, prompt))
        return json.dumps({
            "entity": "pen",
            "act_type": "pick up",
            "delta_s": [
                {"key": "held_object", "new_value": "pen"},
                {"key": "pen", "new_value": "be held"},
            ],
        })

    annotator = EventAnnotator(
        multimodal_model_fn=call_phi,
        model_first=True,
    )
    raw = RawEvent(
        o_t={
            "text": "Visible objects: Pen. Held objects: none.",
            "image": Image.new("RGB", (64, 48), "blue"),
        },
        a_t="pick up the Pen",
        y_t="Held objects:\n- Pen (held)",
        m_t={
            "multimodal": True,
            "dataset": "eb_alfred",
            "last_action_success": 1,
            "env_feedback": "Action succeeded.",
        },
    )

    structured = annotator(raw)

    assert len(calls) == 1
    assert structured.entity == "pen"
    assert structured.act_type == "pick up"
    assert [
        (delta.key, delta.new_value)
        for delta in structured.delta_s
    ] == [
        ("held_object", "pen"),
        ("pen", "be held"),
    ]


def test_eb_alfred_failure_guard_is_scoped_to_explicit_signals():
    failed_by_flag = RawEvent(
        o_t="same observation",
        a_t="pick up the Pen",
        y_t="same observation",
        m_t={"dataset": "eb_alfred", "last_action_success": 0},
    )
    successful = RawEvent(
        o_t="same observation",
        a_t="pick up the Pen",
        y_t="same observation",
        m_t={
            "dataset": "eb_alfred",
            "last_action_success": 1,
            "env_feedback": "Action succeeded.",
        },
    )
    other_dataset = RawEvent(
        o_t="same observation",
        a_t="pick up the Pen",
        y_t="same observation",
        m_t={
            "dataset": "other",
            "last_action_success": 0,
            "env_feedback": "Last action is invalid.",
        },
    )

    assert EventAnnotator._is_explicit_eb_alfred_failure(failed_by_flag)
    assert not EventAnnotator._is_explicit_eb_alfred_failure(successful)
    assert not EventAnnotator._is_explicit_eb_alfred_failure(other_dataset)


def test_phi_grounding_failure_does_not_discard_semantics():
    calls = {"count": 0}

    def call_phi(images, prompt):
        calls["count"] += 1
        if calls["count"] == 1:
            return json.dumps({
                "entity": "sink",
                "act_type": "find",
                "delta_s": [],
            })
        raise RuntimeError("grounding unavailable")

    annotator = EventAnnotator(multimodal_model_fn=call_phi, model_first=True)
    raw = RawEvent(
        o_t={
            "text": "Visible objects:\n- Sink (visible)\n- Faucet (visible)",
            "image": Image.new("RGB", (64, 48), "blue"),
        },
        a_t="find a Faucet",
        y_t="Visible objects:\n- Sink (visible)\n- Faucet (visible)",
        m_t={"multimodal": True, "dataset": "eb_alfred"},
    )

    structured = annotator(raw)

    assert calls["count"] == 2
    assert structured.entity == "faucet"
    assert structured.act_type == "find"
    assert structured.delta_s == []
    assert structured.entities == []
    assert annotator._last_bbox_rejections == [
        "grounding:model_call_failed:RuntimeError"
    ]


def test_phi_put_down_target_comes_from_before_action_held_object():
    raw = RawEvent(
        o_t={"text": "Held objects:\n- Ladle (held)"},
        a_t=CANONICAL_PUT_DOWN,
        y_t="Visible objects:\n- Ladle (visible)",
        m_t={"dataset": "eb_alfred"},
    )

    assert EventAnnotator._extract_eb_alfred_action_target(raw) == "ladle"


def test_parse_action_type_preserves_action_name_verb_phrases():
    for phrase in ("pick up", "put down", "find", "turn on", "turn off"):
        assert EventAnnotator._parse_action_type(phrase) == phrase


class _CaptureAnnotator:
    def __init__(self):
        self.raw = None
        self.key_history = None
        self._last_model_prompt = "phi prompt"
        self._last_model_response = '{"entity":"ladle"}'
        self._last_semantic_prompt = "semantic prompt"
        self._last_semantic_response = '{"entity":"ladle"}'
        self._last_grounding_prompt = "grounding prompt"
        self._last_grounding_response = '{"entities":[]}'
        self._last_grounding_candidates = ["ladle"]
        self._last_bbox_rejections = ["entities[0]:sink:not_event_related"]

    def set_delta_key_history(self, keys):
        self.key_history = set(keys)

    def __call__(self, raw):
        self.raw = raw
        return StructuredEvent(
            time=raw.m_t["timestamp"],
            entity="ladle",
            act_type="pick",
            outcome_type=OutcomeType.STATE_UPDATE,
            delta_s=[StateDiff(key="held_object", new_value="ladle")],
        )


def test_eb_alfred_phi_receives_post_action_image_and_writes_audit():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        before_path = root / "before.png"
        after_path = root / "after.png"
        audit_path = root / "structured_events.jsonl"
        Image.new("RGB", (12, 8), "red").save(before_path)
        Image.new("RGB", (12, 8), "blue").save(after_path)

        planner = MemCompilerVLMPlanner.__new__(MemCompilerVLMPlanner)
        planner.episode_act_feedback = []
        planner._pending_event = {
            "observation_text": "Visible objects: Ladle. Held objects: none.",
            "raw_image_path": str(before_path),
            "action_id": 0,
            "view_action": "0:TEMPORAL_TRACE/K1/ALL/FINE",
            "view_path": "compiled_history.png",
        }
        planner.actions = ["pick up the Ladle"]
        planner.use_phi_model = True
        planner.annotator = _CaptureAnnotator()
        planner.event_stream = EventStream(batch_size=1)
        planner.view_action_executed_counts = {}
        planner.phi_bbox_total = 0
        planner.phi_valid_crop_total = 0
        planner.phi_steps_with_bbox = 0
        planner.phi_steps_with_crop = 0
        planner.text_history = []
        planner._step_idx = 0
        planner.structured_event_log_path = audit_path

        planner.update_info(
            {
                "action_id": 0,
                "env_feedback": "Action succeeded.",
                "last_action_success": 1,
                "task_success": 0,
                "task_progress": 0.25,
                "env_step": 1,
                "before_frame_hash": "before-sha256",
                "post_frame_hash": "post-sha256",
                "metadata_fingerprint": "metadata-sha256",
                "frame_refresh_count": 2,
                "stale_frame": True,
                "grounding_skipped_reason":
                    "stale_post_action_frame_after_refresh",
            },
            result_observation_text="Visible objects: none. Held objects: Ladle (held).",
            reward=1.0,
            task_goal="Pick up the ladle.",
            post_action_image_path=str(after_path),
        )

        captured = planner.annotator.raw
        assert captured is not None
        assert captured.o_t["image"].getpixel((0, 0)) == (0, 0, 255)
        assert captured.m_t["image_phase"] == "post_action"
        assert captured.m_t["before_action_image_path"] == str(before_path)
        assert captured.m_t["before_frame_hash"] == "before-sha256"
        assert captured.m_t["post_frame_hash"] == "post-sha256"
        assert captured.m_t["metadata_fingerprint"] == "metadata-sha256"
        assert captured.m_t["frame_refresh_count"] == 2
        assert captured.m_t["stale_frame"] is True
        assert captured.m_t["skip_visual_grounding"] is True
        assert captured.m_t["grounding_skipped_reason"] == (
            "stale_post_action_frame_after_refresh"
        )
        assert planner.annotator.key_history == set()

        records = [
            json.loads(line)
            for line in audit_path.read_text(encoding="utf-8").splitlines()
        ]
        assert len(records) == 1
        assert records[0]["post_action_image_path"] == str(after_path)
        assert records[0]["phi_image_phase"] == "post_action"
        assert records[0]["before_frame_hash"] == "before-sha256"
        assert records[0]["post_frame_hash"] == "post-sha256"
        assert records[0]["metadata_fingerprint"] == "metadata-sha256"
        assert records[0]["frame_refresh_count"] == 2
        assert records[0]["stale_frame"] is True
        assert records[0]["grounding_skipped_reason"] == (
            "stale_post_action_frame_after_refresh"
        )
        assert records[0]["phi_prompt"] == "phi prompt"
        assert records[0]["phi_semantic_prompt"] == "semantic prompt"
        assert records[0]["phi_semantic_response"] == '{"entity":"ladle"}'
        assert records[0]["phi_grounding_prompt"] == "grounding prompt"
        assert records[0]["phi_grounding_response"] == '{"entities":[]}'
        assert records[0]["phi_grounding_candidates"] == ["ladle"]
        assert records[0]["phi_bbox_rejections"] == [
            "entities[0]:sink:not_event_related"
        ]
        assert records[0]["structured_event"]["entity"] == "ladle"
        assert records[0]["structured_event"]["delta_s"][0]["key"] == "held_object"


def test_text_observation_prefers_the_rgb_matched_metadata_snapshot():
    from types import SimpleNamespace

    from agent_system.environments.env_package.eb_alfred.evaluator import (
        build_text_observation,
    )

    stale_env = SimpleNamespace(
        env=SimpleNamespace(
            last_event=SimpleNamespace(
                metadata={
                    "objects": [
                        {
                            "objectType": "Sink",
                            "visible": True,
                            "isPickedUp": False,
                        }
                    ]
                }
            )
        )
    )
    observation = {
        "event_metadata": {
            "objects": [
                {
                    "objectType": "Faucet",
                    "visible": True,
                    "isPickedUp": False,
                }
            ]
        }
    }

    text = build_text_observation(
        stale_env,
        "Turn on the faucet.",
        0,
        observation=observation,
    )

    assert "- Faucet (visible)" in text
    assert "Sink" not in text


def test_stale_frame_keeps_semantics_but_skips_grounding():
    calls = []

    def call_phi(images, prompt):
        calls.append(prompt)
        return json.dumps({
            "entity": "faucet",
            "act_type": "turn on",
            "delta_s": [{"key": "faucet", "new_value": "on"}],
        })

    annotator = EventAnnotator(
        multimodal_model_fn=call_phi,
        model_first=True,
    )
    raw = RawEvent(
        o_t={
            "text": (
                "Visible objects:\n- Faucet (visible)\n"
                "Faucet is off."
            ),
            "image": Image.new("RGB", (64, 48), "blue"),
        },
        a_t="turn on the Faucet",
        y_t=(
            "Visible objects:\n- Faucet (visible)\n"
            "Faucet is on."
        ),
        m_t={
            "multimodal": True,
            "dataset": "eb_alfred",
            "skip_visual_grounding": True,
            "grounding_skipped_reason":
                "stale_post_action_frame_after_refresh",
        },
    )

    structured = annotator(raw)

    assert len(calls) == 1
    assert structured.entity == "faucet"
    assert structured.act_type == "turn on"
    assert [
        (delta.key, delta.new_value)
        for delta in structured.delta_s
    ] == [("faucet", "on")]
    assert structured.entities == []
    assert annotator._last_grounding_candidates == ["faucet"]
    assert annotator._last_grounding_prompt == ""
    assert annotator._last_grounding_response is None
    assert annotator._last_bbox_rejections == [
        "grounding:skipped:stale_post_action_frame_after_refresh"
    ]
