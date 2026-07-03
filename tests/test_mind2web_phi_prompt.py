import json

from agent_system.event_stream.annotator import EventAnnotator, MIND2WEB_DELTA_KEYS
from agent_system.event_stream.events import RawEvent


def test_default_phi_prompt_keeps_alfworld_style_delta_guidance():
    annotator = EventAnnotator(model_input="prompt")
    prompt = annotator._build_model_prompt(
        RawEvent(
            o_t="You are near drawer 1.",
            a_t="open drawer 1",
            y_t="The drawer 1 is open.",
        )
    )

    assert "Existing tracked keys" in prompt
    assert "held_object" in prompt
    assert "Allowed delta_s.key values" not in prompt


def test_mind2web_phi_prompt_uses_fixed_web_delta_keys():
    annotator = EventAnnotator(model_input="prompt", prompt_profile="mind2web")
    prompt = annotator._build_model_prompt(
        RawEvent(
            o_t='{"summary":"zip field visible"}',
            a_t='{"action_type":"type","target":"input zip enter zip","value":"60602"}',
            y_t='{"status":"typed"}',
            m_t={"dataset": "mind2web", "entity_hint": "input zip enter zip"},
        )
    )

    assert "Mind2Web web-agent trajectories" in prompt
    assert "Allowed delta_s.key values" in prompt
    for key in MIND2WEB_DELTA_KEYS:
        assert key in prompt
    assert "Never invent a new key" in prompt
    assert prompt.count("Example ") == 8
    assert "Example 1 EVENT" in prompt
    assert "Example 4 RETURN" in prompt
    assert '"observation":{"surface_state":"form"' in prompt
    assert '"result":{"executed_operation"' in prompt


def test_mind2web_phi_profile_prefers_model_entity_and_filters_delta_keys():
    def model_fn(_prompt):
        return json.dumps(
            {
                "entity": "zip",
                "act_type": "type",
                "outcome_type": "state_update",
                "delta_s": [
                    {"key": "field_value", "new_value": "60602"},
                    {"key": "freeform_zip_key", "new_value": "60602"},
                    {"key": "choice_value", "new_value": ""},
                ],
                "tags": [],
            }
        )

    annotator = EventAnnotator(
        model_fn=model_fn,
        model_first=True,
        model_input="prompt",
        prompt_profile="mind2web",
    )

    structured = annotator(
        RawEvent(
            o_t='{"summary":"zip field visible"}',
            a_t='{"action_type":"type","target":"input zip enter zip","value":"60602"}',
            y_t='{"status":"typed"}',
            m_t={"dataset": "mind2web", "entity_hint": "input zip enter zip"},
        )
    )

    assert structured.entity == "zip"
    assert [(sd.key, sd.new_value) for sd in structured.delta_s] == [("field_value", "60602")]
