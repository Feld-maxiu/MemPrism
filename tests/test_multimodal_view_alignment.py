import math

from PIL import Image

from agent_system.event_stream.entity_align import extract_entity_images
from agent_system.event_stream.event_stream import EventStream
from agent_system.event_stream.events import (
    EntityBBox,
    OutcomeType,
    RawEvent,
    StateDiff,
    StructuredEvent,
)
from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_compiler.extractors.base import IntermediateStruct
from agent_system.view_compiler.renderers.causal_chain_renderer import (
    DependencyChainRenderer,
)
from agent_system.view_compiler.renderers.action_outcome_renderer import (
    ActionEffectRenderer,
)
from agent_system.view_compiler.renderers.state_table_renderer import (
    EntityStateRenderer,
)
from agent_system.view_compiler.renderers.timeline_renderer import (
    TemporalTraceRenderer,
)
from agent_system.view_compiler.view_types import (
    Granularity,
    TimeWindow,
    ViewAction,
    ViewScope,
    ViewType,
)


def _solid(color):
    return Image.new("RGB", (80, 60), color)


def _contains_color(image, color):
    return color in set(image.convert("RGB").getdata())


def _color_x_bounds(image, color):
    pixels = image.convert("RGB")
    xs = [
        x
        for y in range(pixels.height)
        for x in range(pixels.width)
        if pixels.getpixel((x, y)) == color
    ]
    return min(xs), max(xs)


def _event(step, color):
    event = StructuredEvent(
        time=float(step),
        entity="Ladle",
        act_type="find",
        outcome_type=OutcomeType.STATE_UPDATE,
        delta_s=[StateDiff(key="location", new_value=f"step {step}")],
        tags=["outcome:state_update"],
        obs_image=_solid(color),
        entity_images={"Ladle": _solid(color)},
    )
    event.step_idx = step
    event.action_label = "find a Ladle"
    event.raw_action = event.action_label
    return event


def test_extract_entity_images_rejects_invalid_boxes_and_clamps_valid_box():
    image = _solid("white")
    boxes = [
        EntityBBox("valid", -5, -3, 30, -3, 30, 25, -5, 25),
        EntityBBox("zero", 10, 10, 10, 10, 10, 10, 10, 10),
        EntityBBox("nan", math.nan, 0, 10, 0, 10, 10, 0, 10),
    ]

    crops = extract_entity_images(image, boxes, margin=0, min_size=2)

    assert list(crops) == ["valid"]
    assert crops["valid"].size == (30, 25)


def test_dependency_chain_uses_absolute_step_image_mapping():
    data = IntermediateStruct(
        view_type="dependency_chain",
        entries=[
            {
                "step": 24,
                "role": "linked_previous",
                "entity": "Ladle",
                "action_label": "find a Ladle",
                "outcome_type": "state_update",
                "delta_keys": [],
                "tags": [],
            },
            {
                "step": 29,
                "role": "anchor",
                "entity": "Ladle",
                "action_label": "put down the object in hand",
                "outcome_type": "state_update",
                "delta_keys": ["location=table"],
                "tags": [],
            },
        ],
        obs_images=[_solid("red"), _solid("blue")],
        obs_images_by_step={24: _solid("red"), 29: _solid("blue")},
    )

    image = DependencyChainRenderer().render(data)

    assert _contains_color(image, (255, 0, 0))
    assert _contains_color(image, (0, 0, 255))


def test_temporal_trace_uses_image_step_for_merged_ranges():
    data = IntermediateStruct(
        view_type="temporal_trace",
        entries=[{
            "step": "1-2",
            "image_step": 2,
            "action_label": "find a Sink",
            "outcome_type": "no_observed_change",
            "delta_keys": [],
            "tags": [],
        }],
        obs_images_by_step={2: _solid("blue")},
    )

    image = TemporalTraceRenderer().render(data)

    assert image.width == 760
    assert _contains_color(image, (0, 0, 255))
    assert _color_x_bounds(image, (0, 0, 255))[0] > image.width // 2


def test_compiler_keeps_recent_images_keyed_by_absolute_step_and_latest_crop():
    stream = EventStream(batch_size=1)
    for offset in range(10):
        step = 20 + offset
        color = (offset * 20, 0, 255 - offset * 20)
        structured = _event(step, color)
        raw = RawEvent(
            o_t={"text": f"step {step}", "image": structured.obs_image},
            a_t=structured.action_label,
            y_t="success",
            m_t={"timestamp": float(step), "step_idx": step},
        )
        stream.append(raw, structured, env_idx=0)

    action = ViewAction(
        ViewType.DEPENDENCY_CHAIN,
        ViewScope(time_window=TimeWindow.K1),
        Granularity.COARSE,
    )
    image, data = OpticCompiler().compile_with_data(stream, action)
    entry_steps = {int(entry["step"]) for entry in data.entries}

    assert entry_steps
    assert entry_steps.issubset(data.obs_images_by_step)
    assert min(entry_steps) >= 24
    for step in entry_steps:
        assert _contains_color(image, data.obs_images_by_step[step].getpixel((0, 0)))
    assert data.entity_images["ladle"].getpixel((0, 0)) == (180, 0, 75)

    entity_action = ViewAction(
        ViewType.ENTITY_STATE,
        ViewScope(time_window=TimeWindow.K1),
        Granularity.FINE,
    )
    entity_image, entity_data = OpticCompiler().compile_with_data(
        stream, entity_action)
    assert entity_data.entity_images["ladle"].getpixel((0, 0)) == (180, 0, 75)
    assert entity_image.width == 760
    assert _contains_color(entity_image, (180, 0, 75))
    assert _color_x_bounds(entity_image, (180, 0, 75))[0] > entity_image.width // 2

    effect_action = ViewAction(
        ViewType.ACTION_EFFECT,
        ViewScope(time_window=TimeWindow.K1),
        Granularity.FINE,
    )
    effect_image, _ = OpticCompiler().compile_with_data(stream, effect_action)
    assert effect_image.width == 760
    assert _contains_color(effect_image, (180, 0, 75))
    assert _color_x_bounds(effect_image, (180, 0, 75))[0] > effect_image.width // 2


def _render_multimodal_views(summary):
    observation = _solid("blue")
    entity_crop = _solid("red")

    temporal = TemporalTraceRenderer().render(IntermediateStruct(
        view_type="temporal_trace",
        entries=[{
            "step": 0,
            "image_step": 0,
            "action_label": "find a Ladle",
            "outcome_type": "state_update",
            "delta_keys": ["location=table"],
            "tags": [],
        }],
        summary=summary,
        obs_images_by_step={0: observation},
    ))
    effect = ActionEffectRenderer().render(IntermediateStruct(
        view_type="action_effect",
        entries=[{
            "step": 0,
            "entity": "Ladle",
            "action_group": "find",
            "count": 1,
            "attempts": [{
                "attempt": 1,
                "step": 0,
                "outcome": "state_update",
                "effects": [],
                "tags": [],
            }],
        }],
        summary=summary,
        entity_images={"ladle": entity_crop},
    ))
    state = EntityStateRenderer().render(IntermediateStruct(
        view_type="entity_state",
        entries=[{
            "key": "location",
            "new_value": "table",
            "step": 0,
            "entity": "Ladle",
        }],
        summary=summary,
        entity_images={"ladle": entity_crop},
    ))
    dependency = DependencyChainRenderer().render(IntermediateStruct(
        view_type="dependency_chain",
        entries=[{
            "step": 0,
            "role": "anchor",
            "entity": "Ladle",
            "action_label": "find a Ladle",
            "outcome_type": "state_update",
            "delta_keys": ["location=table"],
            "tags": [],
        }],
        summary=summary,
        obs_images_by_step={0: observation},
    ))
    return [temporal, effect, state, dependency]


def test_multimodal_renderers_do_not_draw_summary_footers():
    first = _render_multimodal_views({
        "key_count": 1,
        "change_count": 2,
        "chain_length": 1,
    })
    second = _render_multimodal_views({
        "key_count": 999,
        "change_count": 888,
        "chain_length": 777,
    })

    for first_image, second_image in zip(first, second):
        assert first_image.size == second_image.size
        assert first_image.tobytes() == second_image.tobytes()


def test_multimodal_entity_state_groups_by_entity_and_draws_entity_name():
    entries = [
        {
            "key": "location",
            "new_value": "table",
            "step": 0,
            "entity": "Ladle",
        },
        {
            "key": "location",
            "new_value": "countertop",
            "step": 1,
            "entity": "Plate",
        },
    ]
    image = EntityStateRenderer().render(IntermediateStruct(
        view_type="entity_state",
        entries=entries,
        entity_images={"ladle": _solid("red"), "plate": _solid("blue")},
    ))

    assert image.info["entity_state_row_count"] == 2

    def render_named_entity(name):
        return EntityStateRenderer().render(IntermediateStruct(
            view_type="entity_state",
            entries=[{
                "key": "location",
                "new_value": "table",
                "step": 0,
                "entity": name,
            }],
            entity_images={name.lower(): _solid("red")},
        ))

    ladle = render_named_entity("Ladle")
    plate = render_named_entity("Plate")
    assert ladle.size == plate.size
    assert ladle.tobytes() != plate.tobytes()


def test_text_only_renderers_keep_legacy_canvas_width():
    temporal = IntermediateStruct(
        view_type="temporal_trace",
        entries=[{
            "step": 0,
            "action_label": "find a Ladle",
            "outcome_type": "state_update",
            "delta_keys": [],
            "tags": [],
        }],
    )
    state = IntermediateStruct(
        view_type="entity_state",
        entries=[{
            "key": "location",
            "new_value": "table",
            "step": 0,
            "entity": "ladle",
        }],
    )
    effect = IntermediateStruct(
        view_type="action_effect",
        entries=[{
            "step": 0,
            "entity": "ladle",
            "action_group": "find",
            "count": 1,
            "attempts": [{
                "attempt": 1,
                "step": 0,
                "outcome": "state_update",
                "effects": [],
                "tags": [],
            }],
        }],
    )

    assert TemporalTraceRenderer().render(temporal).width == 1280
    assert EntityStateRenderer().render(state).width == 1280
    assert ActionEffectRenderer().render(effect).width == 1280
