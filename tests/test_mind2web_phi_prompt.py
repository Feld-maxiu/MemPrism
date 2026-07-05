import json

from agent_system.event_stream.annotator import EventAnnotator, MIND2WEB_DELTA_KEYS
from agent_system.event_stream.events import OutcomeType, RawEvent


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
            o_t='{"html_context":[{"snippet":"<form><input placeholder=\\"Enter zip\\"></form>"}]}',
            a_t='{"action_type":"type","target":"input zip enter zip","value":"60602"}',
            y_t='{"html_context":[{"snippet":"<form><input placeholder=\\"Enter zip\\" value=\\"60602\\"></form>"}]}',
            m_t={"dataset": "mind2web", "entity_hint": "input zip enter zip"},
        )
    )

    assert "Mind2Web web-agent trajectories" in prompt
    assert "Allowed delta_s.key values" in prompt
    for key in MIND2WEB_DELTA_KEYS:
        assert key in prompt
    assert "Never invent a new key" in prompt
    assert "outcome_type" not in prompt
    assert prompt.count("Example ") == 8
    assert "Example 1 EVENT" in prompt
    assert "Example 4 RETURN" in prompt
    assert '"before_clean_html":"<form><input placeholder=' in prompt
    assert '"after_clean_html":"<form><input placeholder=' in prompt
    event_json = json.loads(prompt.rsplit("EVENT:\n", 1)[1])
    assert set(event_json) == {"before_clean_html", "action", "after_clean_html"}
    assert event_json["action"] == {"op": "TYPE", "target": "input zip enter zip", "value": "60602"}
    assert "Enter zip" in event_json["before_clean_html"]
    assert "60602" in event_json["after_clean_html"]


def test_mind2web_phi_prompt_uses_clean_html_event_when_available():
    annotator = EventAnnotator(model_input="prompt", prompt_profile="mind2web")
    phi_event = {
        "before_clean_html": "<header><button>Menu</button></header>",
        "action": {"op": "CLICK", "target": "Menu", "value": None},
        "after_clean_html": "<nav><a>Shop</a><a>Support</a></nav>",
    }
    prompt = annotator._build_model_prompt(
        RawEvent(
            o_t="RAW_BEFORE_SHOULD_NOT_BE_SENT",
            a_t='{"op":"CLICK","target":"Menu","value":null}',
            y_t="RAW_AFTER_SHOULD_NOT_BE_SENT",
            m_t={"dataset": "mind2web", "mind2web_phi_event": phi_event},
        )
    )

    event_json = json.loads(prompt.rsplit("EVENT:\n", 1)[1])
    assert set(event_json) == {"before_clean_html", "action", "after_clean_html"}
    assert event_json["action"] == {"op": "CLICK", "target": "Menu", "value": None}
    assert event_json["before_clean_html"] == "<header><button>Menu</button></header>"
    assert event_json["after_clean_html"] == "<nav><a>Shop</a><a>Support</a></nav>"
    assert "RAW_BEFORE_SHOULD_NOT_BE_SENT" not in prompt
    assert "RAW_AFTER_SHOULD_NOT_BE_SENT" not in prompt


def test_mind2web_rule_profile_defaults_expert_step_to_state_update():
    annotator = EventAnnotator()

    structured = annotator(
        RawEvent(
            o_t='{"summary":"zip field visible"}',
            a_t='{"action_type":"type","target":"input zip enter zip","value":"60602"}',
            y_t='{"status":"typed"}',
            m_t={"dataset": "mind2web", "entity_hint": "input zip enter zip"},
        )
    )

    assert structured.outcome_type == OutcomeType.STATE_UPDATE


def test_mind2web_phi_profile_uses_rule_outcome_and_filters_delta_keys():
    def model_fn(_prompt):
        return json.dumps(
            {
                "outcome_type": "no_observed_change",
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

    assert structured.outcome_type == OutcomeType.STATE_UPDATE
    assert [(sd.key, sd.new_value) for sd in structured.delta_s] == [("field_value", "60602")]


def test_mind2web_phi_profile_accepts_delta_only_response():
    def model_fn(_prompt):
        return json.dumps(
            {
                "delta_s": [
                    {"key": "page_state", "new_value": "inventory search form"},
                ],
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
            o_t='{"summary":"inventory link visible"}',
            a_t='{"action_type":"click","target":"View Inventory","value":null}',
            y_t='{"status":"inventory form visible"}',
            m_t={"dataset": "mind2web", "entity_hint": "View Inventory"},
        )
    )

    assert structured.outcome_type == OutcomeType.STATE_UPDATE
    assert [(sd.key, sd.new_value) for sd in structured.delta_s] == [
        ("page_state", "inventory search form")
    ]
