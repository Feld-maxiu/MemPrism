from PIL import Image, ImageDraw

from agent_system.view_compiler.extractors.base import IntermediateStruct
from agent_system.view_compiler.renderers.base import _get_font
from agent_system.view_compiler.renderers.state_table_renderer import (
    EntityStateRenderer,
    _distribute_extra_widths,
    _wrap_text,
)


def test_distribute_extra_widths_uses_available_canvas():
    widths = _distribute_extra_widths([88, 88, 88], 11)
    assert sum(widths) == 88 * 3 + 11
    assert max(widths) > 88


def test_wrap_text_breaks_long_cell_content_into_multiple_lines():
    draw = ImageDraw.Draw(Image.new("RGB", (200, 80), (255, 255, 255)))
    lines = _wrap_text(
        draw,
        "closed -> open -> moved into microwave with apple still inside",
        _get_font(9),
        60,
    )
    assert len(lines) > 1


def test_state_table_renderer_expands_row_height_for_long_values():
    renderer = EntityStateRenderer()
    data = IntermediateStruct(
        view_type="entity_state",
        entries=[
            {
                "object": "global",
                "attribute": "state",
                "step": step,
                "new_value": "open and still contains the apple after the microwave cycle finished",
            }
            for step in range(6)
        ],
    )
    img = renderer.render(data)
    assert img.width >= renderer.default_width
    assert img.getpixel((4, 4)) == (255, 255, 255)
    assert img.height > 96
    assert img.info["entity_state_row_count"] == 1


def test_state_table_renderer_caps_width_for_many_steps():
    renderer = EntityStateRenderer()
    data = IntermediateStruct(
        view_type="entity_state",
        entries=[
            {
                "object": "cabinet",
                "attribute": "state",
                "step": step,
                "new_value": "open with several long visible objects inside",
            }
            for step in range(24)
        ],
    )
    img = renderer.render(data)
    assert img.width >= renderer.default_width
    assert img.getpixel((4, 4)) == (255, 255, 255)
    assert img.width <= renderer.max_render_width
    assert img.info["state_table_band_count"] == 0
    assert img.info["state_table_steps_per_band"] >= 1
    assert img.info["entity_state_column_count"] in {1, 2}
