#!/usr/bin/env python3
"""Preprocess teacher view data for MiniLM-based encoder training.

Reads legacy distill records (512-dim embeddings, 5-dim global_stats) and
reference policy trajectories, then:
  - Re-encodes observation and goal with MiniLM → 384-dim
  - Expands global_stats from 5 → 8 dims (zero-fill new fields)
  - Optionally builds simple DPO pairs from teacher top actions
  - Outputs .pt files ready for train_memcompiler_view_planner.py

Usage::

    python scripts/preprocess_training_data.py \
        --distill-data data/memcompiler/distill_appworld_test.pt \
        --reference-policy data/memcompiler/reference_policy_appworld_test.jsonl \
        --output-dir data/memcompiler/preprocessed
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from agent_system.event_stream.mind2web_phi_input import build_mind2web_phi_event

MODEL_CACHE = os.path.expanduser(os.environ.get(
    "MEMPRISM_MODEL_CACHE",
    os.environ.get("HF_HOME", "~/.cache/huggingface/hub"),
))
os.environ.setdefault("HF_HOME", MODEL_CACHE)
os.environ.setdefault("TRANSFORMERS_CACHE", MODEL_CACHE)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

OLD_STATS_KEYS = [
    "failure_ratio",
    "state_change_ratio",
    "unique_entities_norm",
    "total_steps_norm",
    "recent_entity_hash",
]
NEW_STATS_KEYS = [
    "failure_ratio",
    "state_change_ratio",
    "unique_entities_norm",
    "total_steps_norm",
    "recent_entity_hash",
    "recent_exception_streak",
    "recent_no_change_streak",
    "recent_state_update_density",
]
OLD_TO_NEW_MAP = [
    0, 1, 2, 3, 4, -1, -1, -1,
]


def _first_present(mapping: Dict[str, Any], keys: Sequence[str], default: Any = "") -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _is_text_encoder_model_dir(path: Path) -> bool:
    return path.is_dir() and (path / "config.json").is_file()


def resolve_text_encoder_model_path(model_name: str = MODEL_NAME, cache_folder: str = MODEL_CACHE) -> str:
    """Prefer local MiniLM folders before falling back to a Hub repo id."""

    expanded_model = Path(os.path.expanduser(model_name))
    expanded_cache = Path(os.path.expanduser(cache_folder))

    if _is_text_encoder_model_dir(expanded_model):
        return str(expanded_model)

    direct_local = expanded_cache / model_name
    if _is_text_encoder_model_dir(direct_local):
        return str(direct_local)

    model_slug = model_name.replace("/", "--")
    snapshot_base = expanded_cache / f"models--{model_slug}" / "snapshots"
    if snapshot_base.is_dir():
        for snapshot in sorted(snapshot_base.iterdir(), reverse=True):
            if _is_text_encoder_model_dir(snapshot):
                return str(snapshot)

    return model_name


def _build_text_encoder() -> Any:
    from sentence_transformers import SentenceTransformer

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    model_path = resolve_text_encoder_model_path(MODEL_NAME, MODEL_CACHE)
    if model_path != MODEL_NAME:
        print(f"  [encoder] loading MiniLM from local path: {model_path}")
        model = SentenceTransformer(model_path)
    else:
        model = SentenceTransformer(MODEL_NAME, cache_folder=MODEL_CACHE)
    model.max_seq_length = 256
    model.eval()
    return model


def load_reference_policies(
    jsonl_paths: Sequence[Path],
    dataset_name: str = "",
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    lookup: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for path in jsonl_paths:
        if not path.exists():
            print(f"  [warn] reference file not found: {path}", file=sys.stderr)
            continue
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                traj = json.loads(line)
                tid = traj["trajectory_id"]
                traj_dataset = str(
                    traj.get("dataset_name")
                    or traj.get("dataset")
                    or dataset_name
                    or ""
                ).strip().lower()
                is_mind2web = traj_dataset == "mind2web"
                goal_text = _first_present(traj, ("goal", "task_goal", "instruction", "task"), "")
                steps = list(traj.get("steps", []))
                for step_idx, step in enumerate(steps):
                    obs_text = _first_present(step, ("observation", "o_t", "obs", "state"), "")
                    action_text = _first_present(step, ("action", "a_t", "env_action"), "")
                    result_text = _first_present(step, ("result", "y_t", "feedback", "outcome", "next_observation"), "")
                    prior_events = []
                    for prior_idx, prior_step in enumerate(steps[:step_idx]):
                        prior_observation = _first_present(prior_step, ("observation", "o_t", "obs", "state"), "")
                        prior_action = _first_present(prior_step, ("action", "a_t", "env_action"), "")
                        after_step = steps[prior_idx + 1] if prior_idx + 1 < len(steps) else {}
                        prior_event = {
                            "step_idx": prior_idx,
                            "o_t": prior_observation,
                            "a_t": prior_action,
                            "y_t": _first_present(
                                prior_step,
                                ("result", "y_t", "feedback", "outcome", "next_observation"),
                                "",
                            ),
                        }
                        if is_mind2web:
                            after_observation = _first_present(
                                after_step,
                                ("observation", "o_t", "obs", "state"),
                                "",
                            )
                            prior_event["after_observation"] = after_observation
                            prior_event["mind2web_phi_event"] = build_mind2web_phi_event(
                                before_observation=prior_step,
                                action=prior_action,
                                after_observation=after_step or after_observation,
                            )
                        prior_events.append(prior_event)
                    key = (tid, step_idx)
                    lookup[key] = {
                        "observation": obs_text,
                        "goal": goal_text,
                        "action": action_text,
                        "result": result_text,
                        "prior_events": prior_events,
                    }
    print(f"  [ref] loaded {len(lookup)} (trajectory_id, step_idx) entries from {len(jsonl_paths)} file(s)")
    return lookup


def load_distill_pt(path: Path) -> List[Dict[str, Any]]:
    data = torch.load(str(path), map_location="cpu", weights_only=False)
    records = data.get("distill_records", [])
    print(f"  [distill] loaded {len(records)} records from {path.name}")
    return records


def load_distill_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    print(f"  [distill] loaded {len(records)} records from {path.name}")
    return records


def load_distill(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".pt":
        return load_distill_pt(path)
    if suffix in (".jsonl", ".json"):
        return load_distill_jsonl(path)
    raise ValueError(f"Unsupported distill format: {suffix}")


def _as_list(tensor_or_list: Any) -> List[float]:
    if isinstance(tensor_or_list, torch.Tensor):
        return tensor_or_list.detach().cpu().tolist()
    if isinstance(tensor_or_list, list):
        return [float(v) for v in tensor_or_list]
    return list(tensor_or_list)


def expand_global_stats(old_stats: List[float]) -> List[float]:
    new_stats: List[float] = []
    for new_idx, old_idx in enumerate(OLD_TO_NEW_MAP):
        if old_idx >= 0:
            new_stats.append(old_stats[old_idx])
        else:
            new_stats.append(0.0)
    return new_stats


def build_phi_annotator(args: argparse.Namespace):
    from scripts.evaluate_optical_view_vs_text_mind2web import _build_phi_annotator

    return _build_phi_annotator(args)


def rebuild_event_feature_tensors(
    prior_events: Sequence[Dict[str, Any]],
    *,
    annotator: Optional[Any] = None,
    window_summary_channel: str = "action_frequency",
    window_size: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from agent_system.view_planner.encoder import EventWindowSummarizer, GLOBAL_STATS_KEYS, extract_global_stats
    from agent_system.view_planner.training.bc_trainer import lightweight_structural_action_costs
    from scripts.generate_memcompiler_distill_data import build_event_stream

    stream = build_event_stream([event for event in prior_events if isinstance(event, dict)], annotator=annotator)
    summarizer = EventWindowSummarizer(window_size=window_size, output_dim=128, channel=window_summary_channel)
    stats = extract_global_stats(stream)
    global_stats = torch.tensor([float(stats.get(key, 0.0)) for key in GLOBAL_STATS_KEYS], dtype=torch.float32)
    action_costs = lightweight_structural_action_costs(stream).detach().cpu().to(dtype=torch.float32)
    return summarizer.summarize(stream), global_stats, action_costs


class Preprocessor:
    def __init__(self):
        self.encoder = _build_text_encoder()
        self.embedding_dim = int(self.encoder.get_embedding_dimension())
        assert self.embedding_dim == 384, f"Expected 384-dim, got {self.embedding_dim}"

    def _to_tensor(self, values: List[float]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32)

    def _encode(self, text: str) -> torch.Tensor:
        if not text:
            return torch.zeros(self.embedding_dim, dtype=torch.float32)
        with torch.no_grad():
            emb = self.encoder.encode(
                [text],
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return emb[0].detach().cpu().to(dtype=torch.float32)

    def process(
        self,
        distill_records: List[Dict[str, Any]],
        ref_lookup: Dict[Tuple[str, int], Dict[str, Any]],
        dataset_name: str = "unknown",
        build_dpo_pairs: bool = True,
        rebuild_event_features: bool = False,
        window_summary_channel: str = "action_frequency",
        annotator: Optional[Any] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        distill_out: List[Dict[str, Any]] = []
        dpo_out: List[Dict[str, Any]] = []
        matched = 0
        missing = 0

        for record in distill_records:
            tid = record.get("trajectory_id", "")
            step_idx = int(record.get("step_idx", 0))
            key = (tid, step_idx)
            ref = ref_lookup.get(key)
            if ref is None:
                missing += 1
                continue
            matched += 1

            obs_text = ref["observation"]
            goal_text = ref["goal"]

            obs_embed = self._encode(obs_text)
            goal_embed = self._encode(goal_text)

            if rebuild_event_features:
                window_summary_tensor, global_stats_tensor, action_costs_tensor = rebuild_event_feature_tensors(
                    ref.get("prior_events", []),
                    annotator=annotator,
                    window_summary_channel=window_summary_channel,
                )
            else:
                old_stats = _as_list(record.get("global_stats", [0.0] * 5))
                global_stats_tensor = self._to_tensor(expand_global_stats(old_stats))
                window_summary_tensor = self._to_tensor(_as_list(record.get("window_summary", [0.0] * 128)))
                action_costs_tensor = self._to_tensor(_as_list(record.get("action_costs", [0.0] * 144)))

            q_T = _as_list(record.get("q_T", [0.0] * 144))

            features = {
                "obs_embed": obs_embed,
                "goal_embed": goal_embed,
                "window_summary": window_summary_tensor,
                "global_stats": global_stats_tensor,
            }

            distill_out.append({
                **features,
                "sample_id": record.get("sample_id", ""),
                "trajectory_id": tid,
                "step_idx": step_idx,
                "q_T": self._to_tensor(q_T),
                "action_costs": action_costs_tensor,
                "teacher_top_actions": record.get("teacher_top_actions", []),
                "teacher_distribution": record.get("teacher_distribution", []),
                "rationales_for_logging": record.get("rationales_for_logging", []),
                "reference_next_action": record.get("reference_next_action", {}),
                "dataset_name": dataset_name,
                "teacher_prompt_version": record.get("teacher_prompt_version", ""),
            })

            if build_dpo_pairs:
                teacher_top = record.get("teacher_top_actions", [])
                if teacher_top:
                    from agent_system.view_compiler.view_types import ALL_VIEW_ACTIONS

                    a_plus_view = teacher_top[0]
                    a_plus_idx = _view_to_index(a_plus_view)
                    a_minus_idx = (a_plus_idx + len(ALL_VIEW_ACTIONS) // 2) % len(ALL_VIEW_ACTIONS)
                    dpo_out.append({
                        **features,
                        "sample_id": record.get("sample_id", ""),
                        "trajectory_id": tid,
                        "step_idx": step_idx,
                        "a_plus": a_plus_idx,
                        "a_minus": a_minus_idx,
                        "pair_type": "teacher_vs_anti",
                        "metadata": {
                            "teacher_top": a_plus_idx,
                            "strategy": "anti_action",
                        },
                    })

        print(f"  [process] matched={matched} missing={missing}")
        print(f"  [process] distill_output={len(distill_out)} dpo_output={len(dpo_out)}")
        return distill_out, dpo_out


def _view_to_index(a_view: Any) -> int:
    from agent_system.view_compiler.view_types import ALL_VIEW_ACTIONS, view_action_from_dict

    if isinstance(a_view, dict):
        va = view_action_from_dict(a_view)
        return int(va.action_index)
    return 0


def save_output(distill: List[Dict[str, Any]], dpo: List[Dict[str, Any]], output_dir: Path, prefix: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    if distill:
        path = output_dir / f"{prefix}_distill.pt"
        torch.save({"distill_records": distill, "metadata": {"source": prefix, "encoder": MODEL_NAME}}, path)
        print(f"  [save] {len(distill)} distill records → {path}")
    if dpo:
        path = output_dir / f"{prefix}_dpo.pt"
        torch.save({"dpo_records": dpo, "metadata": {"source": prefix, "encoder": MODEL_NAME}}, path)
        print(f"  [save] {len(dpo)} dpo records → {path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess teacher data with MiniLM")
    p.add_argument("--distill-data", type=Path, nargs="+", required=True, help="Legacy distill .pt/.jsonl file(s)")
    p.add_argument("--reference-policy", type=Path, nargs="+", required=True, help="Reference policy .jsonl file(s)")
    p.add_argument("--output-dir", type=Path, default=Path("data/memcompiler/preprocessed"))
    p.add_argument("--prefix", default="memcompiler", help="Output file prefix")
    p.add_argument("--dataset-name", default="memcompiler", help="Dataset name for records")
    p.add_argument("--no-dpo", action="store_true", help="Skip building DPO pairs")
    p.add_argument("--rebuild-event-features", action="store_true", help="Recompute window_summary/global_stats/action_costs from reference trajectories.")
    p.add_argument("--window-summary-channel", choices=["legacy", "action_frequency"], default="action_frequency")
    p.add_argument("--phi-backend", choices=["none", "qwen", "api", "vllm"], default="none")
    p.add_argument("--qwen-model-path", default=None)
    p.add_argument("--phi-api-base", default=None)
    p.add_argument("--phi-model-name", default=None)
    p.add_argument("--phi-max-new-tokens", type=int, default=1024)
    p.add_argument("--phi-timeout", type=int, default=300)
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("Preprocessing teacher data with MiniLM encoder")
    print(f"  distill data:   {[str(p) for p in args.distill_data]}")
    print(f"  reference pol.: {[str(p) for p in args.reference_policy]}")
    print(f"  output dir:     {args.output_dir}")
    print(f"  model cache:    {MODEL_CACHE}")
    print(f"  rebuild events: {args.rebuild_event_features}")
    if args.rebuild_event_features:
        print(f"  phi backend:    {args.phi_backend}")
    print("=" * 60)

    ref_lookup = load_reference_policies(args.reference_policy, dataset_name=args.dataset_name)
    if not ref_lookup:
        print("[error] no reference entries loaded; check --reference-policy paths")
        sys.exit(1)

    preprocessor = Preprocessor()
    phi_annotator = None
    if args.rebuild_event_features:
        phi_annotator, phi_enabled = build_phi_annotator(args)
        phi_annotator = phi_annotator if phi_enabled else None

    all_distill: List[Dict[str, Any]] = []
    all_dpo: List[Dict[str, Any]] = []

    for distill_path in args.distill_data:
        records = load_distill(distill_path)
        distill_out, dpo_out = preprocessor.process(
            records,
            ref_lookup,
            dataset_name=args.dataset_name,
            build_dpo_pairs=not args.no_dpo,
            rebuild_event_features=args.rebuild_event_features,
            window_summary_channel=args.window_summary_channel,
            annotator=phi_annotator,
        )
        all_distill.extend(distill_out)
        all_dpo.extend(dpo_out)

    save_output(all_distill, all_dpo, args.output_dir, args.prefix)

    print("=" * 60)
    print("Done.")
    print(f"  Total distill records: {len(all_distill)}")
    print(f"  Total DPO records:     {len(all_dpo)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
