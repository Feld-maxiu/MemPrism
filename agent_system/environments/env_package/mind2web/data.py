from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, List, Mapping

import pandas as pd


SUPPORTED_SPLITS = ("train", "test_task", "test_website", "test_domain")


def _normalize_root(root: Path | str) -> Path:
    return Path(root).expanduser().resolve()


def _split_dir(root: Path, split: str) -> Path:
    if split == "train":
        return root / "data" / "train"
    data_dir = root / "data" / split
    if data_dir.exists():
        return data_dir
    return root / split


def _split_pattern(split: str) -> str:
    return f"{split}_*.json"


def iter_split_files(root: Path | str, split: str) -> List[Path]:
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split: {split}")
    root_path = _normalize_root(root)
    split_dir = _split_dir(root_path, split)
    return sorted(split_dir.glob(_split_pattern(split)))


def load_json_records(path: Path) -> List[Mapping[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, Mapping)]
    if isinstance(payload, Mapping):
        for key in ("data", "records", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, Mapping)]
    raise ValueError(f"Unsupported Mind2Web JSON structure: {path}")


def build_index_records(root: Path | str, splits: Iterable[str]) -> List[dict[str, Any]]:
    root_path = _normalize_root(root)
    rows: List[dict[str, Any]] = []
    for split in splits:
        for source_path in iter_split_files(root_path, split):
            relative_source = source_path.relative_to(root_path).as_posix()
            for task_index, task in enumerate(load_json_records(source_path)):
                annotation_id = str(task.get("annotation_id") or f"{split}:{task_index}")
                question = str(task.get("confirmed_task") or "")
                rows.append(
                    {
                        "id": annotation_id,
                        "question": question,
                        "prompt": question,
                        "metadata": {
                            "source_file": relative_source,
                            "task_index": task_index,
                            "split": split,
                            "annotation_id": annotation_id,
                            "num_steps": len(task.get("actions") or []),
                            "website": str(task.get("website") or ""),
                            "domain": str(task.get("domain") or ""),
                        },
                    }
                )
    return rows


def write_index_parquet(records: Iterable[Mapping[str, Any]], output_path: Path | str) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(list(records), columns=["id", "question", "prompt", "metadata"])
    frame.to_parquet(output, index=False)
    return output


def load_index_parquet(path: Path | str) -> List[dict[str, Any]]:
    frame = pd.read_parquet(path)
    return frame.to_dict(orient="records")


def load_task_from_metadata(root: Path | str, metadata: Mapping[str, Any]) -> Mapping[str, Any]:
    root_path = _normalize_root(root)
    source_file = metadata.get("source_file")
    task_index = int(metadata.get("task_index", 0))
    if not source_file:
        raise ValueError("metadata.source_file is required")
    source_path = root_path / str(source_file)
    tasks = load_json_records(source_path)
    if task_index < 0 or task_index >= len(tasks):
        raise IndexError(f"Task index {task_index} out of range for {source_path}")
    return tasks[task_index]
