#!/usr/bin/env python3
"""Replay EB-ALFRED expert demonstrations in AI2THOR and save trajectory JSONL.

Loads expert annotations (ann_*.json) from the EB-ALFRED dataset, restores each
scene, executes the recorded low-level actions step-by-step, and outputs a
JSONL file with multimodal observation records (text + image paths).

The output format is compatible with the downstream distill-data generator.

Usage::

    python scripts/replay_eb_alfred_expert.py \
        --split base --output data/eb_alfred_expert_trajectories.jsonl \
        --max-trajectories 5
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Path setup — we need both the memcompiler repo and the EmbodiedBench repo
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parents[1]
_EB = _REPO.parent / "EmbodiedBench"
for _p in (_REPO, _EB):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

os.environ.setdefault("DISPLAY", ":1")

from embodiedbench.envs.eb_alfred.thor_connector import ThorConnector
from embodiedbench.envs.eb_alfred import utils as alfred_utils

ALFRED_ENV_PATH = Path(__file__).resolve().parents[2] / "EmbodiedBench" / "embodiedbench" / "envs" / "eb_alfred"
ALFRED_DATA_ROOT = ALFRED_ENV_PATH / "data"
ALFRED_JSON_PATH = ALFRED_DATA_ROOT / "json_2.1.0"
ALFRED_SPLIT_PATH = ALFRED_DATA_ROOT / "splits" / "splits.json"
ALFRED_REWARD_PATH = ALFRED_ENV_PATH / "models" / "config" / "rewards.json"


def normalize_x_display(display: str) -> str:
    """ALFRED's ThorEnv expects the display number without a leading colon."""
    return display.strip().lstrip(":") or "1"


X_DISPLAY = normalize_x_display(os.environ.get("DISPLAY", "1"))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay EB-ALFRED expert demos → trajectory JSONL.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--split", default="base",
                        choices=["base", "common_sense", "complex_instruction",
                                 "spatial", "visual_appearance", "long_horizon"])
    parser.add_argument("--data-path", default=str(ALFRED_DATA_ROOT))
    parser.add_argument("--output", type=Path, required=True,
                        help="Output JSONL file path.")
    parser.add_argument("--image-dir", type=Path, default=None,
                        help="Directory to save observation images. "
                             "Defaults to <output>.images/")
    parser.add_argument("--max-trajectories", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0,
                        help="0-based split index to start from, useful for resuming.")
    parser.add_argument("--skip-indexes", default="",
                        help="Comma-separated 0-based split indexes to skip.")
    parser.add_argument("--append", action="store_true",
                        help="Append JSONL records instead of overwriting output.")
    parser.add_argument("--num-workers", type=int, default=1,
                        help="Run N parallel worker subprocesses and merge shard JSONLs.")
    parser.add_argument("--worker-id", type=int, default=None,
                        help="Internal 0-based worker id. Used by --num-workers parent.")
    parser.add_argument("--shard-dir", type=Path, default=None,
                        help="Directory for per-worker shard JSONLs. Defaults to <output>.shards/.")
    parser.add_argument("--task-timeout", type=int, default=0,
                        help="Seconds before skipping a stuck trajectory in each worker; 0 disables.")
    parser.add_argument("--max-steps-per-trajectory", type=int, default=100)
    parser.add_argument("--resolution", type=int, default=300)
    parser.add_argument("--mask-resolution", type=int, default=300,
                        help="Resolution used by compressed ALFRED interaction masks.")
    parser.add_argument("--no-smooth-nav", action="store_true",
                        help="Disable ALFRED smooth navigation inside va_interact.")
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_split(split_name: str, split_path: Path = ALFRED_SPLIT_PATH) -> List[Dict]:
    with open(split_path) as f:
        data = json.load(f)
    return data[split_name]


def load_expert_annotation(task_entry: Dict, data_path: str) -> Dict:
    """Load the preprocessed expert annotation for a task entry."""
    task = task_entry["task"]
    repeat_idx = task_entry["repeat_idx"]
    pp_dir = os.path.join(data_path, "json_2.1.0", task, "pp")
    ann_file = os.path.join(pp_dir, f"ann_{repeat_idx}.json")
    with open(ann_file) as f:
        return json.load(f)


def extract_high_level_subgoals(expert: Dict, repeat_idx: int) -> List[str]:
    """Extract human-readable subgoal descriptions from expert annotation."""
    turk = expert.get("turk_annotations", {})
    anns = turk.get("anns", [])
    if 0 <= repeat_idx < len(anns) and "high_descs" in anns[repeat_idx]:
        return [str(d).strip() for d in anns[repeat_idx]["high_descs"]]
    # fallback: use tokenized instructions
    instr_tokens = expert.get("ann", {}).get("instr", [])
    return [" ".join(tokens).replace("<<stop>>", "").strip()
            for tokens in instr_tokens if "<<stop>>" not in " ".join(tokens)]


def build_low_level_action_list(expert: Dict) -> List[Dict]:
    """Extract the ordered list of low-level AI2THOR API actions."""
    low_actions = expert.get("plan", {}).get("low_actions", [])
    if not low_actions:
        raise ValueError("Expert annotation has no plan.low_actions")
    return list(low_actions)


def build_text_observation(connector: ThorConnector, instruction: str,
                           step_idx: int) -> str:
    """Build a human-readable text observation from the current scene state."""
    try:
        meta = connector.last_event.metadata
        objects = meta.get("objects", [])
    except Exception:
        objects = []

    visible_lines: List[str] = []
    held_lines: List[str] = []
    for obj in objects:
        name = obj.get("objectType", "unknown")
        if obj.get("isPickedUp"):
            held_lines.append(f"- {name} (held)")
        elif obj.get("visible"):
            visible_lines.append(f"- {name} (visible)")

    parts = [f"Task: {instruction}", f"Step: {step_idx + 1}"]
    if visible_lines:
        parts.append("Visible objects:\n" + "\n".join(visible_lines))
    if held_lines:
        parts.append("Held objects:\n" + "\n".join(held_lines))

    return "\n".join(parts)


def save_frame(connector: ThorConnector, image_dir: Path,
               traj_id: str, step_idx: int) -> Path:
    """Save the current AI2THOR frame as a PNG and return the path."""
    frame = connector.last_event.frame
    img = Image.fromarray(frame)
    out_path = image_dir / f"{traj_id}_step_{step_idx:04d}.png"
    img.save(out_path)
    return out_path


def decompress_interact_mask(
    compressed_mask: List[List[int]],
    source_size: int,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    """Decode ALFRED run-length masks without relying on global constants."""
    mask = np.zeros((source_size, source_size), dtype=np.uint8)
    for start_idx, run_len in compressed_mask:
        end_idx = start_idx + run_len
        for idx in range(start_idx, end_idx):
            row = idx // source_size
            col = idx % source_size
            if row < source_size and col < source_size:
                mask[row, col] = 1

    if (target_height, target_width) != (source_size, source_size):
        mask_img = Image.fromarray(mask * 255)
        mask_img = mask_img.resize((target_width, target_height), Image.NEAREST)
        mask = (np.array(mask_img) > 0).astype(np.uint8)
    return mask


def execute_expert_action(
    connector: ThorConnector,
    action_info: Dict,
    mask_resolution: int,
    smooth_nav: bool,
) -> tuple[bool, str, Any]:
    """Execute one ALFRED expert action with the official mask-based replay path."""
    discrete_action = action_info.get("discrete_action", {})
    action_name = discrete_action.get("action")
    action_args = discrete_action.get("args", {})

    if action_name and action_name not in {"<<stop>>", "<<pad>>", "<<seg>>"}:
        compressed_mask = action_args.get("mask") if isinstance(action_args, dict) else None
        mask = None
        if compressed_mask is not None:
            frame_h, frame_w = connector.last_event.frame.shape[:2]
            mask = decompress_interact_mask(compressed_mask, mask_resolution, frame_h, frame_w)
        success, event, _target_instance_id, err, _api_action = connector.va_interact(
            action_name, interact_mask=mask, smooth_nav=smooth_nav
        )
        return bool(success), err or "", event

    api_action = action_info.get("api_action", {})
    event = connector.step(api_action)
    return bool(event.metadata.get("lastActionSuccess", True)), event.metadata.get("errorMessage", ""), event


# ---------------------------------------------------------------------------
# Main replay loop
# ---------------------------------------------------------------------------
def replay_one_task(
    connector: ThorConnector,
    task_entry: Dict,
    data_path: str,
    image_dir: Path,
    traj_id: str,
    max_steps: int = 100,
    mask_resolution: int = 300,
    smooth_nav: bool = True,
) -> Optional[Dict]:
    """Replay a single expert trajectory and return a trajectory dict."""

    # 1. Load expert data
    expert = load_expert_annotation(task_entry, data_path)
    instruction = task_entry.get("instruction", "")
    repeat_idx = int(task_entry.get("repeat_idx", expert.get("repeat_idx", 0)))
    expert["turk_annotations"]["anns"][repeat_idx]["task_desc"] = instruction
    subgoals = extract_high_level_subgoals(expert, repeat_idx)
    low_actions = build_low_level_action_list(expert)

    if not low_actions:
        print(f"  [SKIP] No low-level actions for {traj_id}")
        return None

    # 2. Restore scene (same logic as EBAlfEnv._reset_controller)
    scene_num = expert["scene"]["scene_num"]
    scene_name = f"FloorPlan{scene_num}"
    object_poses = expert["scene"]["object_poses"]
    object_toggles = expert["scene"]["object_toggles"]
    dirty_and_empty = expert["scene"]["dirty_and_empty"]
    init_action = dict(expert["scene"]["init_action"])

    print(f"  Restoring scene {scene_name}...")
    connector.reset(scene_name)
    connector.restore_scene(object_poses, object_toggles, dirty_and_empty)

    if init_action.get("action") == "TeleportFull":
        init_action.pop("rotateOnTeleport", None)
        init_action["standing"] = True
    connector.step(init_action)

    # Set up task for reward tracking
    args_dict = {
        "data": str(ALFRED_JSON_PATH), "pframe": 300, "fast_epoch": False,
        "use_templated_goals": False, "dout": "exp/model", "pp_folder": "pp",
        "reward_config": str(ALFRED_REWARD_PATH),
        "max_steps": 1000,
    }
    model_args = alfred_utils.dotdict(args_dict)
    connector.set_task(expert, model_args, reward_type="dense",
                       max_episode_length=1000)

    # 3. Replay loop
    steps: List[Dict] = []
    current_high_idx = 0
    limit = min(len(low_actions), max_steps)

    for step_idx in range(limit):
        action_info = low_actions[step_idx]
        api_action = action_info.get("api_action", {})
        high_idx = action_info.get("high_idx", 0)

        # Determine which subgoal we're in
        if high_idx < len(subgoals):
            current_subgoal = subgoals[high_idx]
        else:
            current_subgoal = subgoals[-1] if subgoals else instruction

        # Execute the low-level action using ALFRED's official mask-based path.
        try:
            success, msg, event = execute_expert_action(connector, action_info, mask_resolution, smooth_nav)
        except Exception as exc:
            success = False
            msg = str(exc)

        # Build observation
        text_obs = build_text_observation(connector, instruction, step_idx)
        img_path = save_frame(connector, image_dir, traj_id, step_idx)

        steps.append({
            "observation": text_obs,
            "action": current_subgoal,
            "result": "Success." if success else f"Failed: {msg}",
            "reward": 0.0,
            "done": False,
            "high_idx": high_idx,
            "image_path": str(img_path),
        })

        # Track subgoal transitions
        if high_idx != current_high_idx:
            current_high_idx = high_idx

    # Mark last step as done
    if steps:
        steps[-1]["done"] = True

    # Check task success
    try:
        goal_satisfied = connector.get_goal_satisfied()
    except Exception:
        goal_satisfied = False

    return {
        "trajectory_id": traj_id,
        "goal": instruction,
        "split": task_entry.get("_split", "unknown"),
        "won": bool(goal_satisfied),
        "num_subgoals": len(subgoals),
        "num_steps": len(steps),
        "steps": steps,
    }


def select_split_entries(args: argparse.Namespace) -> tuple[List[Dict], List[tuple[int, Dict]], set[int]]:
    all_entries = load_split(args.split)
    skip_indexes = {int(x) for x in args.skip_indexes.split(",") if x.strip()}
    split_entries = [
        (idx, entry) for idx, entry in enumerate(all_entries)
        if idx >= args.start_index and idx not in skip_indexes
    ]
    if args.worker_id is not None:
        split_entries = [
            (idx, entry) for idx, entry in split_entries
            if idx % args.num_workers == args.worker_id
        ]
    if args.max_trajectories:
        split_entries = split_entries[:args.max_trajectories]
    return all_entries, split_entries, skip_indexes


def raise_timeout(_signum: int, _frame: Any) -> None:
    raise TimeoutError("trajectory replay timed out")


def create_connector(args: argparse.Namespace) -> ThorConnector:
    return ThorConnector(
        x_display=X_DISPLAY,
        player_screen_height=args.resolution,
        player_screen_width=args.resolution,
    )


def run_sequential(args: argparse.Namespace) -> int:
    image_dir = args.image_dir or args.output.with_suffix(".images")
    image_dir.mkdir(parents=True, exist_ok=True)

    all_entries, split_entries, skip_indexes = select_split_entries(args)
    worker_msg = ""
    if args.worker_id is not None:
        worker_msg = f", worker={args.worker_id}/{args.num_workers}"
    print(
        f"Replaying {len(split_entries)} trajectories from split '{args.split}' "
        f"(start_index={args.start_index}, skip={sorted(skip_indexes)}{worker_msg})"
    )
    print(f"Images saved to: {image_dir}")
    print(f"Output: {args.output}")

    connector = create_connector(args)

    written = 0
    mode = "a" if args.append else "w"
    try:
        with open(args.output, mode, encoding="utf-8") as f:
            for _local_i, (split_idx, entry) in enumerate(split_entries):
                traj_id = entry["task"].replace("/", "_")
                print(f"\n[{split_idx + 1}/{len(all_entries)}] {traj_id}")
                print(f"  Instruction: {entry['instruction']}")

                try:
                    if args.task_timeout > 0:
                        signal.signal(signal.SIGALRM, raise_timeout)
                        signal.alarm(args.task_timeout)
                    traj = replay_one_task(
                        connector, entry, args.data_path, image_dir, traj_id,
                        max_steps=args.max_steps_per_trajectory,
                        mask_resolution=args.mask_resolution,
                    )
                except TimeoutError as exc:
                    print(f"  [TIMEOUT] {exc}; skipping split_index={split_idx}")
                    try:
                        connector.stop()
                    except Exception:
                        pass
                    connector = create_connector(args)
                    continue
                except Exception as exc:
                    print(f"  [ERROR] {exc}")
                    continue
                finally:
                    if args.task_timeout > 0:
                        signal.alarm(0)

                if traj is not None:
                    traj["split"] = args.split
                    traj["split_index"] = split_idx
                    f.write(json.dumps(traj, ensure_ascii=False) + "\n")
                    f.flush()
                    written += 1
                    print(f"  Done — {traj['num_steps']} steps, "
                          f"won={traj['won']}, subgoals={traj['num_subgoals']}")
    finally:
        connector.stop()

    print(f"\nWrote {written} trajectories to {args.output}")
    return 0


def shard_output_path(args: argparse.Namespace, worker_id: int) -> Path:
    shard_dir = args.shard_dir or args.output.with_suffix(args.output.suffix + ".shards")
    shard_dir.mkdir(parents=True, exist_ok=True)
    return shard_dir / f"{args.output.stem}.worker{worker_id:02d}.jsonl"


def shard_image_dir(args: argparse.Namespace, worker_id: int) -> Path:
    image_dir = args.image_dir or args.output.with_suffix(".images")
    return image_dir / f"worker_{worker_id:02d}"


def build_worker_command(args: argparse.Namespace, worker_id: int, shard_jsonl: Path, shard_images: Path) -> List[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--split", args.split,
        "--data-path", args.data_path,
        "--output", str(shard_jsonl),
        "--image-dir", str(shard_images),
        "--start-index", str(args.start_index),
        "--skip-indexes", args.skip_indexes,
        "--num-workers", str(args.num_workers),
        "--worker-id", str(worker_id),
        "--task-timeout", str(args.task_timeout),
        "--max-steps-per-trajectory", str(args.max_steps_per_trajectory),
        "--resolution", str(args.resolution),
        "--mask-resolution", str(args.mask_resolution),
    ]
    if args.max_trajectories is not None:
        cmd.extend(["--max-trajectories", str(args.max_trajectories)])
    return cmd


def read_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    records: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def merge_shards(args: argparse.Namespace, shard_paths: List[Path]) -> int:
    records: List[Dict] = []
    if args.append:
        records.extend(read_jsonl(args.output))
    for shard_path in shard_paths:
        records.extend(read_jsonl(shard_path))

    deduped: Dict[tuple[str, int], Dict] = {}
    no_index_records: List[Dict] = []
    for record in records:
        if "split_index" in record:
            deduped[(record.get("split", args.split), int(record["split_index"]))] = record
        else:
            no_index_records.append(record)

    ordered = no_index_records + [
        record for _key, record in sorted(deduped.items(), key=lambda item: item[0][1])
    ]
    with open(args.output, "w", encoding="utf-8") as f:
        for record in ordered:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Merged {len(ordered)} trajectories into {args.output}")
    return len(ordered)


def run_parallel(args: argparse.Namespace) -> int:
    if args.num_workers < 1:
        raise ValueError("--num-workers must be >= 1")
    if args.num_workers == 1:
        return run_sequential(args)

    image_dir = args.image_dir or args.output.with_suffix(".images")
    image_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = [shard_output_path(args, wid) for wid in range(args.num_workers)]
    shard_image_dirs = [shard_image_dir(args, wid) for wid in range(args.num_workers)]

    if not args.append:
        for shard_path in shard_paths:
            if shard_path.exists():
                shard_path.unlink()

    print(f"Launching {args.num_workers} EB-ALFRED replay workers for split '{args.split}'")
    print(f"Final output: {args.output}")
    print(f"Final image dir: {image_dir}")
    print(f"Shard dir: {args.shard_dir or args.output.with_suffix(args.output.suffix + '.shards')}")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    procs: List[tuple[int, subprocess.Popen]] = []
    for wid, shard_path in enumerate(shard_paths):
        shard_image_dirs[wid].mkdir(parents=True, exist_ok=True)
        cmd = build_worker_command(args, wid, shard_path, shard_image_dirs[wid])
        print(f"[parent] start worker {wid}: output={shard_path} images={shard_image_dirs[wid]}")
        procs.append((wid, subprocess.Popen(cmd, env=env)))

    failures: List[tuple[int, int]] = []
    for wid, proc in procs:
        code = proc.wait()
        if code != 0:
            failures.append((wid, code))
        print(f"[parent] worker {wid} exited with code {code}")

    if failures:
        print(f"[parent] worker failures: {failures}")
        return 1

    merge_shards(args, shard_paths)
    return 0


def main() -> int:
    args = parse_args()
    if args.worker_id is not None:
        return run_sequential(args)
    return run_parallel(args)


if __name__ == "__main__":
    raise SystemExit(main())
