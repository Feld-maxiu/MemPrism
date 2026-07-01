import json
import shutil
import uuid
from pathlib import Path

import pandas as pd


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _case_root(case_name: str) -> Path:
    base = Path.cwd() / "tmp_test_mind2web"
    base.mkdir(parents=True, exist_ok=True)
    root = base / f"{case_name}_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _make_task(annotation_id: str = "task-1"):
    return {
        "annotation_id": annotation_id,
        "website": "example",
        "domain": "shopping",
        "subdomain": "www",
        "confirmed_task": "Search for a flight to Boston",
        "actions": [
            {
                "action_uid": "step-1",
                "cleaned_html": '<html><body><input backend_node_id="10" type="search" placeholder="Search flights" /></body></html>',
                "raw_html": '<html><body><input backend_node_id="10" type="search" placeholder="Search flights" /></body></html>',
                "operation": {"op": "TYPE", "value": "Boston"},
                "pos_candidates": [
                    {
                        "backend_node_id": "10",
                        "tag": "input",
                        "attributes": json.dumps({"placeholder": "Search flights", "type": "search"}),
                        "is_original_target": True,
                        "is_top_level_target": True,
                    }
                ],
                "neg_candidates": [],
            }
        ],
    }


def test_build_index_records_only_contains_lightweight_fields():
    from agent_system.environments.env_package.mind2web.data import build_index_records

    case_root = _case_root("index_records")
    try:
        root = case_root / "Mind2Web"
        task_path = root / "data" / "test_task" / "test_task_0.json"
        _write_json(task_path, [_make_task()])

        records = build_index_records(root, splits=["test_task"])

        assert len(records) == 1
        record = records[0]
        assert set(record.keys()) == {"id", "question", "prompt", "metadata"}
        assert record["question"] == "Search for a flight to Boston"
        assert record["prompt"] == "Search for a flight to Boston"
        assert "cleaned_html" not in json.dumps(record, ensure_ascii=False)
        assert record["metadata"] == {
            "source_file": "data/test_task/test_task_0.json",
            "task_index": 0,
            "split": "test_task",
            "annotation_id": "task-1",
            "num_steps": 1,
            "website": "example",
            "domain": "shopping",
        }
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_write_index_parquet_round_trips_metadata():
    from agent_system.environments.env_package.mind2web.data import build_index_records, write_index_parquet

    case_root = _case_root("write_parquet")
    try:
        root = case_root / "Mind2Web"
        task_path = root / "data" / "test_task" / "test_task_0.json"
        _write_json(task_path, [_make_task()])

        output_path = case_root / "prepared.parquet"
        write_index_parquet(build_index_records(root, splits=["test_task"]), output_path)

        frame = pd.read_parquet(output_path)
        assert list(frame.columns) == ["id", "question", "prompt", "metadata"]
        assert frame.iloc[0]["metadata"]["source_file"] == "data/test_task/test_task_0.json"
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_load_task_from_metadata_recovers_original_task():
    from agent_system.environments.env_package.mind2web.data import build_index_records, load_task_from_metadata

    case_root = _case_root("load_task")
    try:
        root = case_root / "Mind2Web"
        task_path = root / "data" / "test_domain" / "test_domain_0.json"
        tasks = [_make_task(annotation_id="task-42")]
        _write_json(task_path, tasks)

        metadata = build_index_records(root, splits=["test_domain"])[0]["metadata"]
        loaded_task = load_task_from_metadata(root, metadata)

        assert loaded_task["annotation_id"] == "task-42"
        assert loaded_task["actions"][0]["operation"]["op"] == "TYPE"
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_choose_html_field_prefers_cleaned_html_when_positive_candidates_exist():
    from agent_system.environments.env_package.mind2web.snapshot import choose_html_field

    action = {
        "cleaned_html": "<button>Go</button>",
        "raw_html": "<a>Fallback</a>",
        "pos_candidates": [{"backend_node_id": "1"}],
    }

    assert choose_html_field(action) == "cleaned_html"


def test_snapshot_falls_back_to_raw_html_when_cleaned_html_produces_no_refs():
    from agent_system.environments.env_package.mind2web.snapshot import build_openclaw_style_snapshot

    action = {
        "cleaned_html": "<html><body><div>plain text only</div></body></html>",
        "raw_html": '<html><body><button backend_node_id="20">Submit</button></body></html>',
        "operation": {"op": "CLICK"},
        "pos_candidates": [{"backend_node_id": "20", "tag": "button", "attributes": "{}"}],
    }

    snapshot = build_openclaw_style_snapshot(action)

    assert snapshot.used_raw_fallback is True
    assert snapshot.html_field_used == "raw_html"
    assert snapshot.snapshot_text.startswith("- button")
    assert snapshot.elements[0].ref == "e1"
    assert snapshot.elements[0].backend_node_id == "20"


def test_snapshot_force_includes_gold_even_when_element_is_not_interactive():
    from agent_system.environments.env_package.mind2web.snapshot import build_openclaw_style_snapshot

    action = {
        "cleaned_html": '<html><body><div backend_node_id="42">Gold target</div></body></html>',
        "raw_html": '<html><body><div backend_node_id="42">Gold target</div></body></html>',
        "operation": {"op": "CLICK"},
        "pos_candidates": [{"backend_node_id": "42", "tag": "div", "attributes": "{}"}],
    }

    snapshot = build_openclaw_style_snapshot(action)

    assert len(snapshot.elements) == 1
    assert snapshot.elements[0].backend_node_id == "42"
    assert "[ref=e1]" in snapshot.snapshot_text
    assert "Gold target" in snapshot.snapshot_text


def test_snapshot_filters_hidden_input_and_marks_duplicate_names():
    from agent_system.environments.env_package.mind2web.snapshot import build_openclaw_style_snapshot

    action = {
        "cleaned_html": (
            '<html><body>'
            '<input backend_node_id="1" type="hidden" value="secret" />'
            '<input backend_node_id="2" type="text" placeholder="Search" />'
            '<input backend_node_id="3" type="text" placeholder="Search" />'
            "</body></html>"
        ),
        "raw_html": "",
        "operation": {"op": "TYPE", "value": "Boston"},
        "pos_candidates": [{"backend_node_id": "2", "tag": "input", "attributes": "{}"}],
    }

    snapshot = build_openclaw_style_snapshot(action)

    assert "secret" not in snapshot.snapshot_text
    assert len(snapshot.elements) == 2
    assert "[nth=1]" in snapshot.snapshot_text
    assert "[nth=2]" in snapshot.snapshot_text


def test_snapshot_without_interactive_elements_emits_fallback_tree_repr():
    from agent_system.environments.env_package.mind2web.snapshot import build_openclaw_style_snapshot

    action = {
        "cleaned_html": "<html><body><section><div>Hello world</div></section></body></html>",
        "raw_html": "",
        "operation": {"op": "CLICK"},
        "pos_candidates": [],
    }

    snapshot = build_openclaw_style_snapshot(action)

    assert snapshot.elements == []
    assert "(no interactive elements)" in snapshot.snapshot_text
    assert "Hello world" in snapshot.snapshot_text


def test_snapshot_truncates_large_element_lists_but_keeps_gold_element():
    from agent_system.environments.env_package.mind2web.snapshot import build_openclaw_style_snapshot

    html = "<html><body>" + "".join(
        f'<button backend_node_id="{idx}">Button {idx}</button>'
        for idx in range(1, 21)
    ) + "</body></html>"
    action = {
        "cleaned_html": html,
        "raw_html": html,
        "operation": {"op": "CLICK"},
        "pos_candidates": [{"backend_node_id": "20", "tag": "button", "attributes": "{}"}],
    }

    snapshot = build_openclaw_style_snapshot(action, max_lines=4, max_chars=220)

    assert len(snapshot.elements) <= 4
    assert any(element.backend_node_id == "20" for element in snapshot.elements)
    assert "Button 20" in snapshot.snapshot_text
    assert "omitted" in snapshot.snapshot_text
