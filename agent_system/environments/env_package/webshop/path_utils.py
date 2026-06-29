import os
from typing import Optional, Tuple


def _candidate_data_dirs(
    data_root: Optional[str] = None,
    package_data_dir: Optional[str] = None,
) -> list[str]:
    roots = []

    resolved_data_root = data_root or os.environ.get("WEBSHOP_DATA_ROOT")
    if resolved_data_root:
        nested_data_dir = os.path.join(resolved_data_root, "data")
        if os.path.isdir(nested_data_dir):
            roots.append(nested_data_dir)
        roots.append(resolved_data_root)

    if package_data_dir is None:
        package_data_dir = os.path.join(os.path.dirname(__file__), "webshop", "data")
    roots.append(package_data_dir)

    deduped_roots = []
    seen = set()
    for root in roots:
        normalized = os.path.normpath(root)
        if normalized not in seen:
            deduped_roots.append(root)
            seen.add(normalized)
    return deduped_roots


def _resolve_existing_path(candidate_dirs: list[str], filenames: list[str]) -> str:
    first_candidate = os.path.join(candidate_dirs[0], filenames[0])
    for directory in candidate_dirs:
        for filename in filenames:
            candidate = os.path.join(directory, filename)
            if os.path.exists(candidate):
                return candidate
    return first_candidate


def resolve_webshop_data_paths(
    use_small: bool,
    data_root: Optional[str] = None,
    package_data_dir: Optional[str] = None,
) -> Tuple[str, str]:
    candidate_dirs = _candidate_data_dirs(
        data_root=data_root,
        package_data_dir=package_data_dir,
    )

    if use_small:
        file_candidates = ["items_shuffle_1000.json", "items_shuffle.json"]
        attr_candidates = ["items_ins_v2_1000.json", "items_ins_v2.json"]
    else:
        file_candidates = ["items_shuffle.json", "items_shuffle_1000.json"]
        attr_candidates = ["items_ins_v2.json", "items_ins_v2_1000.json"]

    file_path = _resolve_existing_path(candidate_dirs, file_candidates)
    attr_path = _resolve_existing_path(candidate_dirs, attr_candidates)
    return file_path, attr_path
