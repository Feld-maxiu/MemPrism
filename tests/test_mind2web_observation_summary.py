import json


def _observation_payload():
    return {
        "html_context_mode": "candidate_windows",
        "html_context": [
            {
                "backend_node_id": "17213",
                "snippet": (
                    '<section backend_node_id="17186">'
                    "<h2>Destination Charging</h2>"
                    "<p>Power at Your Destination. Destination Charging sites are conveniently situated.</p>"
                    '<a backend_node_id="17213" title="Find Us">Find Us</a>'
                    '<a backend_node_id="17214" title="Learn More">Learn More</a>'
                    "</section>"
                ),
            }
        ],
        "operation_hint": {"op": "CLICK", "value": ""},
        "positive_candidates": [
            {
                "backend_node_id": "17213",
                "tag": "a",
                "attributes": {
                    "backend_node_id": "17213",
                    "title": "Find Us",
                    "is_clickable": "true",
                },
                "is_original_target": False,
                "is_top_level_target": True,
            }
        ],
        "negative_candidates": [
            {
                "backend_node_id": "16732",
                "tag": "header",
                "attributes": {
                    "backend_node_id": "16732",
                    "class": "tds-site-header",
                    "id": "tds-site-header",
                },
            }
        ],
        "chosen_target": {
            "backend_node_id": "17213",
            "tag": "a",
            "attributes": {
                "backend_node_id": "17213",
                "title": "Find Us",
                "is_clickable": "true",
            },
        },
        "html_stats": {
            "original_cleaned_html_chars": 24605,
            "snippet_count": 1,
            "snippet_chars": 250,
        },
    }


def test_summarize_mind2web_observation_extracts_stable_web_state():
    from agent_system.event_stream.mind2web_observation_summary import summarize_mind2web_observation

    summary = summarize_mind2web_observation(json.dumps(_observation_payload()))

    assert summary["schema"] == "mind2web_observation_summary.v1"
    assert summary["action_op"] == "CLICK"
    assert summary["focus_label"] == "Find Us"
    assert summary["focus_kind"] == "link"
    assert summary["page_topic"] == "Destination Charging"
    assert "Find Us" in summary["visible_ctas"]
    assert "Learn More" in summary["visible_ctas"]
    assert "header" in summary["landmarks"]
    assert "backend_node_id" not in json.dumps(summary)


def test_diff_mind2web_summaries_reports_key_updates():
    from agent_system.event_stream.mind2web_observation_summary import diff_mind2web_summaries

    before = {
        "surface_state": "navigation_menu",
        "focus_label": "Charging",
        "page_topic": None,
        "visible_ctas": [],
        "state_flags": {"menu_open": True},
    }
    after = {
        "surface_state": "content_section",
        "focus_label": "Find Us",
        "page_topic": "Destination Charging",
        "visible_ctas": ["Find Us", "Learn More"],
        "state_flags": {"menu_open": False},
    }

    delta = diff_mind2web_summaries(before, after)

    assert "surface_state" in delta["changed_keys"]
    assert delta["updates"]["focus_label"]["new"] == "Find Us"
    assert delta["updates"]["page_topic"]["new"] == "Destination Charging"
    assert delta["updates"]["state_flags.menu_open"]["old"] is True
    assert delta["updates"]["state_flags.menu_open"]["new"] is False


def test_build_mind2web_phi_event_uses_before_action_after_clean_html():
    from agent_system.event_stream.mind2web_phi_input import build_mind2web_phi_event

    before = _observation_payload()
    after = _observation_payload()
    after["html_context"][0]["snippet"] = (
        '<section backend_node_id="17186">'
        "<h2>Location Results</h2>"
        "<p>Choose a destination charging location.</p>"
        '<button backend_node_id="18001" title="Apply">Apply</button>'
        "</section>"
    )
    after["chosen_target"]["attributes"]["title"] = "Apply"
    after["chosen_target"]["backend_node_id"] = "18001"
    after["positive_candidates"][0]["attributes"]["title"] = "Apply"
    after["positive_candidates"][0]["backend_node_id"] = "18001"

    event = build_mind2web_phi_event(
        before_observation=json.dumps(before),
        action={"action_type": "click", "target": "Find Us", "value": None},
        after_observation=json.dumps(after),
    )

    assert set(event) == {"before_clean_html", "action", "after_clean_html"}
    assert event["action"] == {"op": "CLICK", "target": "Find Us", "value": None}
    assert "Destination Charging" in event["before_clean_html"]
    assert "Find Us" in event["before_clean_html"]
    assert "Location Results" in event["after_clean_html"]
    assert "Apply" in event["after_clean_html"]


def test_build_mind2web_phi_event_prefers_direct_cleaned_html():
    from agent_system.event_stream.mind2web_phi_input import build_mind2web_phi_event

    event = build_mind2web_phi_event(
        before_observation={"cleaned_html": "<main><button>Search</button></main>"},
        action={"op": "CLICK", "target": "Search", "value": None},
        after_observation={"cleaned_html": "<main><section>Results</section></main>"},
    )

    assert event["before_clean_html"] == "<main><button>Search</button></main>"
    assert event["after_clean_html"] == "<main><section>Results</section></main>"


def test_summary_handles_mind2web_window_artifacts_without_false_dialog():
    from agent_system.event_stream.mind2web_observation_summary import summarize_mind2web_observation

    payload = _observation_payload()
    payload["html_context"][0]["snippet"] = (
        'ion backend_node_id="17186"> Destination Charging : Power at Your Destination '
        'Destination Charging sites are conveniently situated. <button title="Close Modal">Close</button> '
        "Find Us Learn More"
    )
    payload["negative_candidates"][0]["attributes"]["class"] = "tds-shell dialog-off-canvas-main-canvas"

    summary = summarize_mind2web_observation(json.dumps(payload))

    assert summary["page_topic"] == "Destination Charging"
    assert summary["state_flags"]["has_dialog"] is False
    assert summary["surface_state"] == "content_section"


def test_summary_separates_global_navigation_from_local_content_actions():
    from agent_system.event_stream.mind2web_observation_summary import summarize_mind2web_observation

    payload = _observation_payload()
    payload["html_context"][0]["snippet"] = (
        "<header>"
        '<a title="Model S">Model S</a><a title="Model 3">Model 3</a>'
        "</header>"
        "<main>"
        "Destination Charging : Power at Your Destination. "
        '<a backend_node_id="17213" title="Find Us">Find Us</a>'
        '<a backend_node_id="17214" title="Learn More">Learn More</a>'
        "</main>"
    )
    payload["negative_candidates"].append(
        {
            "backend_node_id": "200",
            "tag": "a",
            "attributes": {
                "backend_node_id": "200",
                "title": "Model S",
                "bounding_box_rect": "200,40,80,30",
                "class": "site-nav-item",
                "is_clickable": "true",
            },
        }
    )

    summary = summarize_mind2web_observation(json.dumps(payload))

    assert summary["page_topic"] == "Destination Charging"
    assert "Find Us" in summary["visible_ctas"]
    assert "Learn More" in summary["visible_ctas"]
    assert "Model S" not in summary["visible_ctas"]
    assert "Model S" in summary["global_nav_items"]
    assert summary["focal_text"].startswith("Destination Charging")


def test_summary_prefers_first_topic_occurrence_and_cleans_truncated_tags():
    from agent_system.event_stream.mind2web_observation_summary import summarize_mind2web_observation

    payload = _observation_payload()
    payload["html_context"][0]["snippet"] = (
        'Destination Charging : Power at Your Destination. '
        "Destination Charging sites are convenient. "
        '<a backend_node_id="17213" title="Find Us">Find Us</a> < a backen'
    )

    summary = summarize_mind2web_observation(json.dumps(payload))

    assert summary["focal_text"].startswith("Destination Charging : Power")
    assert "<" not in summary["focal_text"]
    assert "backend_node_id" not in summary["focal_text"]
