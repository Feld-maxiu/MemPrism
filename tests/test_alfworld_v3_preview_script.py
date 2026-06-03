from pathlib import Path
import shutil
import uuid

from PIL import Image

from scripts.render_alfworld_v3_preview import render_preview_images


def test_render_preview_images_writes_four_v3_images():
    output_dir = Path.cwd() / ".test_alfworld_v3_preview" / str(uuid.uuid4())
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        output_paths = render_preview_images(output_dir)

        assert [path.name for path in output_paths] == [
            "01_temporal_trace.png",
            "02_action_effect.png",
            "03_entity_state.png",
            "04_dependency_chain.png",
        ]

        for path in output_paths:
            assert path.exists()
            assert path.stat().st_size > 0
            with Image.open(path) as image:
                assert image.width > 0
                assert image.height > 0
    finally:
        shutil.rmtree(output_dir, ignore_errors=True)
