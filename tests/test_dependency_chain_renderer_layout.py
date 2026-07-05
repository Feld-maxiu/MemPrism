from PIL import Image, ImageDraw
from agent_system.view_compiler.extractors.base import IntermediateStruct
from agent_system.view_compiler.renderers.base import _get_font
from agent_system.view_compiler.renderers.causal_chain_renderer import DependencyChainRenderer


def test_dependency_chain_renderer_uses_compact_history_with_expanded_anchor():
    renderer = DependencyChainRenderer()
    data = IntermediateStruct(
        view_type="dependency_chain",
        entries=[
            {
                "step": 0,
                "role": "linked_previous",
                "entity": "mug 1",
                "action_label": "examine mug 1 near the cabinet before trying to place it",
                "act_type": "inspect",
                "outcome_type": "no_observed_change",
                "delta_keys": [],
                "tags": [],
            },
            {
                "step": 1,
                "role": "linked_previous",
                "entity": "mug 1",
                "action_label": "take mug 1 from sink 1 after noticing it was left there",
                "act_type": "take",
                "outcome_type": "state_update",
                "delta_keys": ["agent:held_object=mug 1"],
                "tags": [],
            },
            {
                "step": 2,
                "role": "linked_previous",
                "entity": "mug 1",
                "action_label": "walk back to cabinet 2 while still holding the mug",
                "act_type": "move",
                "outcome_type": "state_update",
                "delta_keys": ["agent:location=cabinet 2"],
                "tags": [],
            },
            {
                "step": 3,
                "role": "anchor",
                "entity": "mug 1",
                "action_label": "put mug 1 in cabinet 2",
                "act_type": "put",
                "outcome_type": "exception",
                "delta_keys": [],
                "tags": [],
            },
        ],
        summary={"anchor_step": 3, "chain_length": 4, "total_events": 4},
        highlights=[3],
    )

    img = renderer.render(data)

    assert img.width <= renderer.max_render_width
    assert renderer.max_render_width <= 860
    assert img.info["dependency_chain_layout"] == "hybrid_compact"
    assert img.info["dependency_chain_history_count"] == 3
    assert img.info["dependency_chain_anchor_count"] == 1
    assert img.info["dependency_chain_history_line_limit"] == 2
    assert img.info["dependency_chain_footer_keys"] == ["chain_length"]
    assert img.info["dependency_chain_history_row_style"] == "temporal_trace_summary"
    assert img.info["dependency_chain_history_summary_example"].startswith(
        "Step 1 | action: examine mug 1"
    )
    assert "entity:" not in img.info["dependency_chain_history_summary_example"]
    assert "linked_previous" not in img.info["dependency_chain_history_summary_example"]


def test_dependency_chain_renderer_formats_changes_as_key_to_new_value():
    renderer = DependencyChainRenderer()

    assert renderer._format_changes(["agent:held_object=mug 1"]) == "agent:held_object->mug 1"


def test_dependency_chain_renderer_anchor_changes_line_uses_colon_and_arrow_format():
    renderer = DependencyChainRenderer()
    measure = ImageDraw.Draw(Image.new("RGB", (840, 32), (255, 255, 255)))

    lines = renderer._anchor_lines(
        {
            "step": 3,
            "entity": "mug 1",
            "action_label": "put mug 1 in cabinet 2",
            "act_type": "put",
            "outcome_type": "exception",
            "delta_keys": ["agent:held_object=mug 1"],
            "tags": [],
        },
        measure,
        _get_font(16),
        700,
    )

    assert any("Changes: agent:held_object->mug 1" in " ".join(block) for block in lines)
    assert not any("entity" in " ".join(block).lower() for block in lines)
