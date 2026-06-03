#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_ALFWORLD_ROOT = REPO_ROOT / "agent_system" / "environments" / "env_package" / "alfworld"
for path in (REPO_ROOT, LOCAL_ALFWORLD_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_compiler.view_types import ALL_VIEW_ACTIONS, ViewAction, view_action_from_dict, view_action_to_dict
from agent_system.view_planner.training.candidate_verification import build_candidate_views
from scripts.evaluate_memcompiler_planner_alfworld import build_view_prompt, load_policy_model
from scripts.evaluate_optical_view_vs_text_alfworld import VLMModelClient, encode_image_base64, parse_prediction
from scripts.evaluate_gpt_reference_policy_alfworld import snap_to_admissible, write_json, write_jsonl
from scripts.evaluate_optical_view_vs_text_alfworld import _append_step_to_stream
from scripts.train_memcompiler_view_planner import load_torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Step D2 DPO pairs for ALFWorld using target-VLM-aware candidate verification.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--planner-checkpoint", type=Path, required=True)
    parser.add_argument("--distill-data", type=Path, required=True)
    parser.add_argument("--reference-policy", type=Path, required=True)
    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--amr-model", default="/home/Administrator/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--output-pt", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-stats", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--candidate-k", type=int, default=12)
    parser.add_argument("--pair-margin", type=float, default=0.25)
    parser.add_argument("--lambda-cost", type=float, default=0.05)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--vlm-image-max-side", type=int, default=896)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--recent-trace-steps", type=int, default=4)
    return parser.parse_args()


def load_reference_trajectories(path: Path) -> Dict[Tuple[str, int], Dict[str, Any]]:
    lookup: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            traj = json.loads(line)
            tid = str(traj.get("trajectory_id", ""))
            goal = str(traj.get("goal", ""))
            steps = traj.get("steps", []) or []
            for step_idx, step in enumerate(steps):
                step_payload = dict(step)
                step_payload["goal"] = goal
                step_payload["trajectory_id"] = tid
                step_payload["step_idx"] = step_idx
                step_payload["steps_prefix"] = steps[:step_idx]
                lookup[(tid, step_idx)] = step_payload
    return lookup


def build_event_stream_from_prefix(steps: Sequence[Dict[str, Any]]):
    from agent_system.event_stream.event_stream import EventStream
    from agent_system.event_stream.annotator import EventAnnotator

    stream = EventStream(batch_size=1)
    annotator = EventAnnotator()
    for i, step in enumerate(steps):
        _append_step_to_stream(stream, step, i, annotator=annotator)
    return stream


def render_cost(compiler: OpticCompiler, stream: Any, action: ViewAction) -> float:
    if hasattr(compiler, "estimate_tokens"):
        try:
            return float(compiler.estimate_tokens(stream, action, env_idx=0))
        except Exception:
            pass
    filtered = action.scope.to_scope_filter().apply(stream, env_idx=0)
    raw_events, _ = filtered.get_env_stream(0)
    return float(max(len(raw_events), 1))


def _extract_action_block(text: str) -> str:
    parsed = parse_prediction(text)
    if parsed and parsed.get("action"):
        return str(parsed["action"])
    m = re.search(r"</?action\s*>\s*(.*?)\s*</action\s*>", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"[^\w<]action\s*>\s*(.*?)\s*</action\s*>", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return ""


def predict_action_with_view(
    client: VLMModelClient,
    model_name: str,
    goal: str,
    observation: str,
    admissible: Sequence[str],
    image: Any,
    recent_trace_steps: int,
    history_steps: Sequence[Dict[str, Any]],
    max_side: int,
) -> Dict[str, Any]:
    prompt = build_view_prompt(goal, observation, admissible, recent_trace_steps, history_steps)
    image_b64 = encode_image_base64(image, max_side=max_side)
    result = client.chat(
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            ],
        }],
        temperature=0.0,
        max_tokens=256,
    )
    choices = result.get("choices", [])
    response = choices[0].get("message", {}).get("content", "") if choices else ""
    raw_action = _extract_action_block(response)
    snapped = snap_to_admissible(raw_action or "", admissible)
    return {
        "response": response,
        "raw_action": raw_action,
        "snapped_action": snapped,
    }


def extract_action_semantics(
    client: VLMModelClient,
    model_name: str,
    goal: str,
    observation: str,
    admissible: Sequence[str],
    reference_action: str,
    predicted_action: str,
) -> Dict[str, Any]:
    prompt = f"""You are an information extraction system for ALFWorld actions.
For each action text, extract action_type (single verb) and entities (objects in the action).

=== EXAMPLE ===
Task goal (context only): put a clean mug in the cabinet
Reference action: go to sinkbasin 1
Predicted action: open drawer 1
Expected output:
{{"reference": {{"action_type": "go", "entities": ["sinkbasin 1"]}}, "predicted": {{"action_type": "open", "entities": ["drawer 1"]}}}}

Note: "mug" and "cabinet" are in the GOAL, but NOT in the action texts, so they are NOT extracted.
Note: action_type is "go", NOT "go to sinkbasin 1".
=== END EXAMPLE ===

action_type closed set: go, open, close, take, put, clean, heat, cool, examine, look, use

Task goal (context only, do NOT extract from here):
{goal}

Reference action:
{reference_action}

Predicted action:
{predicted_action}

Return ONLY a JSON object:
{{"reference": {{"action_type": "VERB", "entities": [...]}}, "predicted": {{"action_type": "VERB", "entities": [...]}}}}

Each entity MUST appear verbatim in the action text. action_type is ONE WORD from the closed set.
"""
    result = client.chat(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=256,
    )
    choices = result.get("choices", [])
    response = choices[0].get("message", {}).get("content", "") if choices else ""
    text = response.strip()
    text = re.sub(r"^```json", "", text).strip()
    text = re.sub(r"^```", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    data = json.loads(text)
    return normalize_semantic_extraction(data)


def normalize_semantic_extraction(data: Mapping[str, Any]) -> Dict[str, Any]:
    def _norm_branch(branch: Mapping[str, Any]) -> Dict[str, Any]:
        action_type = str(branch.get("action_type", "") or "").strip().lower()
        entities_raw = branch.get("entities", []) or []
        if not isinstance(entities_raw, list):
            entities_raw = [entities_raw]
        entities: List[str] = []
        for item in entities_raw:
            text = str(item or "").strip().lower()
            if text and text not in entities:
                entities.append(text)
        return {"action_type": action_type, "entities": entities}

    return {
        "reference": _norm_branch(data.get("reference", {}) if isinstance(data, Mapping) else {}),
        "predicted": _norm_branch(data.get("predicted", {}) if isinstance(data, Mapping) else {}),
    }


def compute_amr(extracted: Mapping[str, Any]) -> Dict[str, Any]:
    ref = extracted["reference"]
    pred = extracted["predicted"]
    ref_type = ref.get("action_type", "")
    pred_type = pred.get("action_type", "")
    ref_entities = set(ref.get("entities", []))
    pred_entities = set(pred.get("entities", []))
    type_match = bool(ref_type and pred_type and ref_type == pred_type)
    overlap = sorted(ref_entities & pred_entities)
    if ref_entities and pred_entities and ref_entities == pred_entities:
        entity_match_mode = "full"
    elif overlap:
        entity_match_mode = "partial"
    else:
        entity_match_mode = "none"

    if type_match and entity_match_mode == "full":
        amr = 1.0
    elif type_match and entity_match_mode == "partial":
        amr = 0.75
    elif type_match:
        amr = 0.5
    elif entity_match_mode != "none":
        amr = 0.25
    else:
        amr = 0.0
    return {
        "amr": amr,
        "type_match": type_match,
        "reference_entities": sorted(ref_entities),
        "predicted_entities": sorted(pred_entities),
        "entity_overlap": overlap,
        "entity_match_mode": entity_match_mode,
        "amr_reason": f"type_match={type_match}, entity_match_mode={entity_match_mode}, overlap={overlap}",
    }


def choose_positive(scored: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return sorted(scored, key=lambda x: (-x["amr"], x["cost_norm"], -x["score"]))[0]


def is_better(plus: Dict[str, Any], minus: Dict[str, Any], margin: float) -> bool:
    if plus["action_index"] == minus["action_index"]:
        return False
    return plus["amr"] > minus["amr"] and plus["score"] - minus["score"] >= margin


def pair_record(base_record: Mapping[str, Any], plus: Dict[str, Any], minus: Dict[str, Any], pair_type: str) -> Dict[str, Any]:
    return {
        "obs_embed": base_record["obs_embed"],
        "goal_embed": base_record["goal_embed"],
        "window_summary": base_record["window_summary"],
        "global_stats": base_record["global_stats"],
        "sample_id": base_record.get("sample_id", ""),
        "trajectory_id": base_record["trajectory_id"],
        "step_idx": int(base_record["step_idx"]),
        "a_plus": plus["view_action"],
        "a_minus": minus["view_action"],
        "pair_type": pair_type,
        "metadata": {
            "amr_plus": plus["amr"],
            "amr_minus": minus["amr"],
            "cost_plus": plus["cost_norm"],
            "cost_minus": minus["cost_norm"],
            "score_plus": plus["score"],
            "score_minus": minus["score"],
            "source_plus": plus["source"],
            "source_minus": minus["source"],
            "reference_action_text": plus["reference_action_text"],
            "predicted_action_plus": plus["predicted_action"],
            "predicted_action_minus": minus["predicted_action"],
            "reference_action_type": plus["reference_action_type"],
            "predicted_action_type_plus": plus["predicted_action_type"],
            "predicted_action_type_minus": minus["predicted_action_type"],
            "reference_entities": plus["reference_entities"],
            "predicted_entities_plus": plus["predicted_entities"],
            "predicted_entities_minus": minus["predicted_entities"],
            "entity_match_mode_plus": plus["entity_match_mode"],
            "entity_match_mode_minus": minus["entity_match_mode"],
            "amr_reason_plus": plus["amr_reason"],
            "amr_reason_minus": minus["amr_reason"],
        },
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    distill_obj = load_torch(args.distill_data)
    distill_records = distill_obj.get("distill_records", distill_obj)
    ref_lookup = load_reference_trajectories(args.reference_policy)
    model = load_policy_model(args.planner_checkpoint, device, args)
    compiler = OpticCompiler()
    client = VLMModelClient(args.api_base, args.amr_model, timeout=args.timeout)

    args.output_pt.parent.mkdir(parents=True, exist_ok=True)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_stats.parent.mkdir(parents=True, exist_ok=True)

    pt_records: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "total_states": 0,
        "paired_states": 0,
        "hard_negative_pairs": 0,
        "random_negative_pairs": 0,
        "skipped_missing_ref": 0,
        "skipped_extraction_error": 0,
        "amr_hist": {"1.0": 0, "0.75": 0, "0.5": 0, "0.25": 0, "0.0": 0},
        "positive_source_hist": {},
    }

    subset = distill_records[args.start_index:]
    if args.max_samples > 0:
        subset = subset[: args.max_samples]

    for idx, record in enumerate(subset, start=1):
        stats["total_states"] += 1
        tid = str(record["trajectory_id"])
        step_idx = int(record["step_idx"])
        ref_step = ref_lookup.get((tid, step_idx))
        if ref_step is None:
            stats["skipped_missing_ref"] += 1
            continue

        history_steps = ref_step["steps_prefix"]
        stream = build_event_stream_from_prefix(history_steps)
        observation = str(ref_step.get("observation", ""))
        goal = str(ref_step.get("goal", ""))
        admissible = [str(x) for x in (ref_step.get("admissible_commands") or [])]
        reference_action_text = str(ref_step.get("action") or ref_step.get("raw_action") or "")

        batch = {
            "obs_embed": record["obs_embed"].unsqueeze(0).to(device),
            "goal_embed": record["goal_embed"].unsqueeze(0).to(device),
            "window_summary": record["window_summary"].unsqueeze(0).to(device),
            "global_stats": record["global_stats"].unsqueeze(0).to(device),
        }
        with torch.no_grad():
            z_t = model.encode(batch)

        teacher_dist = record.get("teacher_distribution") or record.get("teacher_top_actions") or []
        candidates = build_candidate_views(z_t=z_t, teacher_dist=teacher_dist, planner=model.planner, K=args.candidate_k, seed=args.seed + step_idx)

        raw_scores: List[Dict[str, Any]] = []
        extraction_failed = False
        raw_costs: List[float] = []

        def _predict_one(candidate):
            image = compiler.compile(
                stream=stream, view_action=candidate.a_view, env_idx=0,
                observation=observation, task_goal=goal,
            )
            pred = predict_action_with_view(
                client=client, model_name=args.amr_model, goal=goal,
                observation=observation, admissible=admissible, image=image,
                recent_trace_steps=args.recent_trace_steps,
                history_steps=history_steps, max_side=args.vlm_image_max_side,
            )
            return candidate, pred

        pred_map: Dict[int, Tuple[Any, Dict[str, Any]]] = {}
        max_workers = min(len(candidates), 12)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_predict_one, c): c for c in candidates}
            for future in as_completed(futures):
                candidate, pred = future.result()
                pred_map[candidate.a_view.action_index] = (candidate, pred)

        def _extract_one(candidate, pred):
            amr_predicted_action = pred["raw_action"] or pred["snapped_action"]
            extracted = extract_action_semantics(
                client=client, model_name=args.amr_model, goal=goal,
                observation=observation, admissible=admissible,
                reference_action=reference_action_text,
                predicted_action=amr_predicted_action,
            )
            amr_info = compute_amr(extracted)
            cost = render_cost(compiler, stream, candidate.a_view)
            return candidate, pred, extracted, amr_info, cost

        extract_map: Dict[int, Tuple[Any, ...]] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for idx, (candidate, pred) in pred_map.items():
                futures[executor.submit(_extract_one, candidate, pred)] = idx
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    candidate, pred, extracted, amr_info, cost = future.result()
                except Exception as exc:
                    extraction_failed = True
                    amr_info = {
                        "amr": 0.0, "type_match": False,
                        "reference_entities": [], "predicted_entities": [],
                        "entity_overlap": [], "entity_match_mode": "none",
                        "amr_reason": f"extraction_error: {exc}",
                    }
                    extracted = {
                        "reference": {"action_type": "", "entities": []},
                        "predicted": {"action_type": "", "entities": []},
                    }
                    candidate, pred = pred_map[idx]
                    cost = render_cost(compiler, stream, candidate.a_view)
                raw_costs.append(cost)
                raw_scores.append({
                    "view_action": view_action_to_dict(candidate.a_view),
                    "action_index": candidate.a_view.action_index,
                    "source": candidate.source,
                    "predicted_action": pred["snapped_action"],
                    "predicted_action_raw": pred["raw_action"],
                    "reference_action_text": reference_action_text,
                    "reference_action_type": extracted["reference"]["action_type"],
                    "predicted_action_type": extracted["predicted"]["action_type"],
                    "reference_entities": extracted["reference"]["entities"],
                    "predicted_entities": extracted["predicted"]["entities"],
                    "cost_raw": cost,
                    "model_output": pred["response"],
                    **amr_info,
                })
                stats["amr_hist"][str(amr_info["amr"])] = \
                    stats["amr_hist"].get(str(amr_info["amr"]), 0) + 1

        if extraction_failed:
            stats["skipped_extraction_error"] += 1

        max_cost = max(raw_costs) if raw_costs else 1.0
        if max_cost <= 0:
            max_cost = 1.0
        for item in raw_scores:
            item["cost_norm"] = float(item["cost_raw"]) / max_cost
            item["score"] = float(item["amr"]) - args.lambda_cost * item["cost_norm"]

        plus = choose_positive(raw_scores)
        if plus["amr"] < 0.5:
            plus = None
        if plus is not None:
            stats["positive_source_hist"][plus["source"]] = stats["positive_source_hist"].get(plus["source"], 0) + 1

            hard_pool = [x for x in raw_scores if x["source"] in {"teacher", "planner", "axis_perturb_tau", "axis_perturb_sigma", "axis_perturb_gamma"} and is_better(plus, x, args.pair_margin)]
            random_pool = [x for x in raw_scores if str(x["source"]).startswith("random") and is_better(plus, x, args.pair_margin)]

            chosen_pairs: List[Tuple[str, Dict[str, Any]]] = []
            if hard_pool:
                minus = max(hard_pool, key=lambda x: x["score"])
                pt_records.append(pair_record(record, plus, minus, "hard_negative"))
                chosen_pairs.append(("hard_negative", minus))
                stats["hard_negative_pairs"] += 1
            if random_pool:
                minus = max(random_pool, key=lambda x: x["score"])
                pt_records.append(pair_record(record, plus, minus, "random_negative"))
                chosen_pairs.append(("random_negative", minus))
                stats["random_negative_pairs"] += 1
            if chosen_pairs:
                stats["paired_states"] += 1
        else:
            chosen_pairs = []

        audit_rows.append({
            "trajectory_id": tid,
            "step_idx": step_idx,
            "goal": goal,
            "observation": observation,
            "reference_action": reference_action_text,
            "positive": plus,
            "candidates": raw_scores,
            "pairs": [{"pair_type": pair_type, "minus": minus} for pair_type, minus in chosen_pairs],
            "positive_skipped": (plus is None),
        })

        if args.save_every > 0 and idx % args.save_every == 0:
            torch.save({"dpo_records": pt_records, "metadata": stats}, args.output_pt)
            write_jsonl(args.output_jsonl, audit_rows)
            write_json(args.output_stats, stats)
            print(f"[partial] processed={idx} pairs={len(pt_records)}")

    torch.save({"dpo_records": pt_records, "metadata": stats}, args.output_pt)
    write_jsonl(args.output_jsonl, audit_rows)
    write_json(args.output_stats, stats)
    print(json.dumps({"pairs": len(pt_records), **stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
