#!/usr/bin/env python3
"""Evaluate a trained MemCompiler view planner on Mind2Web offline replay.

This is the Mind2Web analogue of ``evaluate_memcompiler_planner_alfworld.py``:
at each offline decision point it selects one planner view, renders that view as
an image, asks the task VLM to emit a Mind2Web ``ref=eN`` action, and compares
the action against the human gold step.  Because Mind2Web is offline, the next
observation is the next dataset snapshot rather than the result of executing in
a live browser.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.environments.env_package.mind2web.data import load_index_parquet  # noqa: E402
from agent_system.environments.env_package.mind2web.replay_env import (  # noqa: E402
    Mind2WebReplayEnv,
    parse_model_action,
)
from agent_system.environments.prompts.mind2web import DEFAULT_ACTION_SCHEMA, SOLVER_SYSTEM_PROMPT  # noqa: E402
from agent_system.event_stream.event_stream import EventStream  # noqa: E402
from agent_system.event_stream.mind2web_observation_summary import (  # noqa: E402
    diff_mind2web_summaries,
    summarize_mind2web_observation,
)
from agent_system.view_compiler.compiler import OpticCompiler  # noqa: E402
from agent_system.view_compiler.view_types import get_action_by_index, view_action_to_dict  # noqa: E402
from scripts.evaluate_optical_view_vs_text_mind2web import (  # noqa: E402
    VLMModelClient,
    _append_step_to_stream,
    _build_phi_annotator,
    collect_image_metadata,
    encode_image_base64,
    validate_model_id,
    write_json,
)
from scripts.evaluate_qwen_mind2web import (  # noqa: E402
    _chat_with_optional_stop,
    _require_chat_result,
    _response_text,
    build_chat_token_counter,
)


def _default_planner_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate MemCompiler planner views with Mind2Web offline replay.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mind2web-data", type=Path, required=True)
    parser.add_argument("--index-parquet", type=Path, required=True)
    parser.add_argument("--planner-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--recent-trace-steps", type=int, default=2)
    parser.add_argument("--disable-recent-trace", action="store_true")

    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--model-name", default="/home/Administrator/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-context-length", type=int, default=32768)
    parser.add_argument("--tokenizer-path", default="")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--mock", action="store_true", help="Use gold refs without calling the task VLM.")

    parser.add_argument("--planner-device", default=_default_planner_device())
    parser.add_argument(
        "--window-summary-channel",
        choices=["legacy", "action_frequency"],
        default="action_frequency",
    )
    parser.add_argument("--vlm-image-max-side", type=int, default=672)
    parser.add_argument("--save-view-dir", type=Path, default=None)
    parser.add_argument("--save-view-every", type=int, default=1)

    parser.add_argument("--phi-backend", choices=["qwen", "api", "vllm"], default="vllm")
    parser.add_argument("--qwen-model-path", default="/home/Administrator/models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--phi-api-base", default="http://localhost:8001/v1")
    parser.add_argument("--phi-model-name", default="/home/Administrator/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--phi-max-new-tokens", type=int, default=1024)
    parser.add_argument("--phi-timeout", type=int, default=300)
    parser.add_argument("--print-every", type=int, default=25)
    return parser.parse_args()


def _checkpoint_config(checkpoint: Mapping[str, Any]) -> Dict[str, Any]:
    config = dict(checkpoint.get("config", {}) or {})
    defaults = {
        "d_model": 512,
        "obs_dim": 384,
        "goal_dim": 384,
        "n_heads": 8,
        "n_layers": 4,
        "d_feedforward": 1024,
        "dropout": 0.1,
    }
    for key, value in defaults.items():
        config.setdefault(key, value)
    return config


def load_policy_model(path: Path, device: Any) -> Any:
    from scripts.train_memcompiler_view_planner import ViewPolicyModel, load_torch

    checkpoint = load_torch(path)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    cfg = _checkpoint_config(checkpoint)
    model = ViewPolicyModel(
        d_model=int(cfg["d_model"]),
        obs_dim=int(cfg.get("obs_dim", 384)),
        goal_dim=int(cfg.get("goal_dim", 384)),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        d_feedforward=int(cfg["d_feedforward"]),
        dropout=float(cfg["dropout"]),
    )
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    else:
        if "encoder_state_dict" in checkpoint:
            model.encoder.load_state_dict(checkpoint["encoder_state_dict"], strict=False)
        if "planner_state_dict" in checkpoint:
            model.planner.load_state_dict(checkpoint["planner_state_dict"], strict=False)
    model.to(device)
    model.eval()
    return model


def _global_stats_tensor(stream: EventStream) -> torch.Tensor:
    import torch
    from agent_system.view_planner.encoder import GLOBAL_STATS_KEYS, extract_global_stats

    stats = extract_global_stats(stream)
    return torch.tensor([float(stats.get(key, 0.0)) for key in GLOBAL_STATS_KEYS], dtype=torch.float32)


def predict_view_action(
    model: Any,
    stream: EventStream,
    observation: str,
    goal: str,
    summarizer: Any,
    text_encoder: Any,
    device: Any,
) -> Tuple[Any, int]:
    import torch

    obs_embed = text_encoder.encode(observation).to(device)
    goal_embed = text_encoder.encode(goal).to(device)
    features = {
        "obs_embed": obs_embed.unsqueeze(0),
        "goal_embed": goal_embed.unsqueeze(0),
        "window_summary": summarizer.summarize(stream, env_idx=0).unsqueeze(0),
        "global_stats": _global_stats_tensor(stream).unsqueeze(0),
    }
    batch = {key: value.to(device) for key, value in features.items()}
    with torch.no_grad():
        logits = model(batch)
        action_idx = int(logits.argmax(dim=-1).item())
    return get_action_by_index(action_idx), action_idx


def render_planner_view(
    compiler: OpticCompiler,
    stream: EventStream,
    view_action: Any,
    observation: str,
    goal: str,
) -> Tuple[Any, Dict[str, Any]]:
    image = compiler.compile(
        stream=stream,
        view_action=view_action,
        env_idx=0,
        observation=observation,
        task_goal=goal,
    )
    meta = collect_image_metadata(
        image,
        source="planner_view",
        view_type=view_action.view_type.name.lower(),
        original_size=image.size,
        trace_size=None,
    )
    meta["view_action"] = view_action_to_dict(view_action)
    meta["recent_trace_rendered_in_image"] = False
    return image, meta


def _safe_name(value: str, fallback: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip()).strip("._")
    return text[:120] or fallback


def save_view_image(
    save_dir: Optional[Path],
    trajectory_id: str,
    step_idx: int,
    image: Any,
    save_every: int,
) -> str:
    if save_dir is None or save_every <= 0 or step_idx % save_every != 0:
        return ""
    episode_dir = save_dir / _safe_name(trajectory_id, "episode")
    episode_dir.mkdir(parents=True, exist_ok=True)
    path = episode_dir / f"step_{step_idx:03d}.png"
    image.save(path)
    return str(path)


def _truncate(text: Any, limit: int) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 20)] + " ...[truncated]"


def format_recent_expert_trace(history: Sequence[Mapping[str, Any]], recent_trace_steps: int) -> str:
    if recent_trace_steps <= 0:
        return "(disabled)"
    recent = list(history)[-recent_trace_steps:]
    if not recent:
        return "(none)"
    blocks: List[str] = []
    for item in recent:
        step_idx = int(item.get("step_idx", 0))
        blocks.append(
            "\n".join(
                [
                    f"Step {step_idx}:",
                    f"observation: {_truncate(item.get('observation'), 2200)}",
                    f"expert_action: {_truncate(item.get('expert_action'), 600)}",
                    f"next_observation: {_truncate(item.get('result'), 1200)}",
                ]
            )
        )
    return "\n\n".join(blocks)


def _previous_expert_actions(history: Sequence[Mapping[str, Any]], history_length: int) -> str:
    if history_length <= 0:
        return "(none)"
    recent = list(history)[-history_length:]
    if not recent:
        return "(none)"
    return "\n".join(str(item.get("expert_action") or "").strip() for item in recent if str(item.get("expert_action") or "").strip()) or "(none)"


def build_task_prompt_text(
    *,
    goal: str,
    observation: str,
    html_field: str,
    step_idx: int,
    expert_history: Sequence[Mapping[str, Any]],
    history_length: int,
    recent_trace_steps: int,
    view_action: Mapping[str, Any],
) -> str:
    previous_actions = _previous_expert_actions(expert_history, history_length)
    recent_trace = format_recent_expert_trace(expert_history, recent_trace_steps)
    view_action_text = json.dumps(dict(view_action), ensure_ascii=False)
    return (
        f"[Step {int(step_idx)}]\n"
        f"Current task:\n{str(goal or '').strip() or 'Unknown task'}\n\n"
        f"Current page snapshot (source={str(html_field or 'unknown').strip() or 'unknown'}):\n"
        f"{str(observation or '').strip()}\n\n"
        "Previous expert actions:\n"
        f"{previous_actions}\n\n"
        "Recent expert trace (text only; this trace is not rendered into the attached image):\n"
        f"{recent_trace}\n\n"
        "Attached image:\n"
        "The image is one MemCompiler planner-selected optical view rendered from prior expert events only. "
        "It does not contain a RecentTrace panel. Use it as auxiliary history, but choose a ref from the current page snapshot above.\n"
        f"planner_view_action: {view_action_text}\n\n"
        "Action format:\n"
        f"{DEFAULT_ACTION_SCHEMA}\n"
    ).strip()


def build_task_messages(prompt_text: str, image_b64: Optional[str]) -> List[Dict[str, Any]]:
    if image_b64:
        content: Any = [
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
        ]
    else:
        content = prompt_text
    return [
        {"role": "system", "content": SOLVER_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _gold_mock_action(info: Mapping[str, Any]) -> Dict[str, Any]:
    gold = info.get("gold_action") or {}
    snapshot = info.get("snapshot")
    positive_ids = {str(x).strip() for x in (gold.get("positive_backend_node_ids") or []) if str(x).strip()}
    ref = ""
    if snapshot is not None:
        for element in getattr(snapshot, "elements", []):
            if str(getattr(element, "backend_node_id", "")).strip() in positive_ids:
                ref = str(getattr(element, "ref", ""))
                break
        if not ref and getattr(snapshot, "elements", []):
            ref = str(snapshot.elements[0].ref)
    return {
        "op": str(gold.get("op") or "CLICK").upper(),
        "ref": ref or "e1",
        "value": gold.get("value"),
    }


def _expert_action_for_step(task: Mapping[str, Any], step_idx: int, gold_action: Mapping[str, Any]) -> str:
    raw_steps = task.get("actions") or []
    if step_idx < len(raw_steps) and isinstance(raw_steps[step_idx], Mapping):
        from scripts.prepare_mind2web_reference_trajectories import build_reference_action, choose_target

        raw_step = raw_steps[step_idx]
        pos_candidates = [item for item in (raw_step.get("pos_candidates") or []) if isinstance(item, Mapping)]
        return json.dumps(build_reference_action(raw_step, choose_target(pos_candidates)), ensure_ascii=False)

    payload = {
        "action_type": str(gold_action.get("op") or "CLICK").strip().lower(),
        "target": None,
        "value": gold_action.get("value"),
    }
    return json.dumps(payload, ensure_ascii=False)


def _compact_snapshot_summary(value: Any, max_chars: int = 1200) -> Dict[str, Any]:
    text = str(value or "")
    labels: List[str] = []
    for match in re.finditer(r'-\s*(?P<role>\w+)\s+"(?P<label>[^"]+)"', text):
        label = match.group("label").strip()
        if label and label not in labels:
            labels.append(label)
        if len(labels) >= 12:
            break
    lower = text.lower()
    return {
        "schema": "mind2web_compact_snapshot_summary.v1",
        "surface_state": "compact_snapshot" if text.strip() else "empty_snapshot",
        "focus_label": labels[0] if labels else None,
        "focus_kind": None,
        "visible_ctas": labels,
        "state_flags": {
            "has_form": any(term in lower for term in ("textbox", "combobox", "searchbox", "textarea")),
            "has_search": "search" in lower,
            "menu_open": "menu" in lower,
        },
        "focal_text": text[:max_chars],
    }


def _summary_for_phi(value: Any) -> Dict[str, Any]:
    summary = summarize_mind2web_observation(value)
    if any(summary.get(key) for key in ("focus_label", "page_topic", "visible_ctas", "landmarks", "focal_text")):
        return summary
    return _compact_snapshot_summary(value)


def _annotator_stats(annotator: Optional[Any]) -> Dict[str, Any]:
    stats = getattr(annotator, "stats", None)
    if isinstance(stats, dict):
        return dict(stats)
    return {}


def _require_phi_annotation_success(
    annotator: Optional[Any],
    before: Mapping[str, Any],
    *,
    context: str,
) -> None:
    after = _annotator_stats(annotator)
    if not after:
        return
    model_invalid_delta = int(after.get("model_invalid", 0)) - int(before.get("model_invalid", 0))
    rule_only_delta = int(after.get("rule_only", 0)) - int(before.get("rule_only", 0))
    if model_invalid_delta > 0 or rule_only_delta > 0:
        last_error = str(after.get("last_model_error") or "").strip()
        detail = f": {last_error}" if last_error else ""
        raise RuntimeError(
            f"Mind2Web phi annotation failed during {context}{detail}. "
            "Refusing to continue with rule-only/no-delta events. "
            "Check --phi-api-base, --phi-model-name, and results/phi_invalid_samples.jsonl."
        )


def _append_expert_event(
    stream: EventStream,
    *,
    step_idx: int,
    observation: str,
    expert_action: str,
    result: str,
    annotator: Optional[Any],
) -> None:
    observation_summary = _summary_for_phi(observation)
    next_summary = _summary_for_phi(result)
    result_summary = {
        "schema": "mind2web_event_result_summary.v1",
        "next_summary": next_summary,
        "summary_delta": diff_mind2web_summaries(observation_summary, next_summary),
    }
    step = {
        "o_t": json.dumps(observation_summary, ensure_ascii=False),
        "a_t": expert_action,
        "y_t": json.dumps(result_summary, ensure_ascii=False),
        "r_t": 1.0,
        "metadata": {
            "dataset": "mind2web",
            "human_action_repr": expert_action,
            "summary_source": "mind2web_observation_summary",
        },
    }
    before_stats = _annotator_stats(annotator)
    _append_step_to_stream(stream, step, step_idx, annotator=annotator)
    _require_phi_annotation_success(
        annotator,
        before_stats,
        context=f"eval step {step_idx}",
    )


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def _metrics(episodes: Sequence[Mapping[str, Any]], steps: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    episode_count = len(episodes)
    step_count = len(steps)
    correct_steps = sum(1 for step in steps if step.get("is_correct"))
    total_gold_steps = sum(int(ep.get("total_steps", 0)) for ep in episodes)
    parse_failed = sum(1 for step in steps if step.get("parse_failed"))
    invalid_ref = sum(1 for step in steps if step.get("invalid_ref"))
    wins = sum(1 for ep in episodes if ep.get("won"))
    return {
        "episodes": episode_count,
        "steps": step_count,
        "total_steps": total_gold_steps,
        "won": wins,
        "success_rate": wins / episode_count if episode_count else 0.0,
        "num_correct_steps": correct_steps,
        "action_accuracy": correct_steps / step_count if step_count else 0.0,
        "episode_action_accuracy": (
            sum(float(ep.get("action_accuracy", 0.0)) for ep in episodes) / episode_count
            if episode_count
            else 0.0
        ),
        "parse_failed_rate": parse_failed / step_count if step_count else 0.0,
        "invalid_ref_rate": invalid_ref / step_count if step_count else 0.0,
    }


def run_evaluation(
    *,
    mind2web_data: Path | str,
    index_parquet: Path | str,
    planner_checkpoint: Path | str,
    output_dir: Path | str,
    client: Optional[Any] = None,
    phi_annotator: Optional[Any] = None,
    history_length: int = 4,
    recent_trace_steps: int = 2,
    limit: int = 0,
    start_index: int = 0,
    temperature: float = 0.0,
    max_tokens: int = 512,
    max_context_length: int = 32768,
    token_counter: Optional[Callable[[List[Dict[str, Any]]], int]] = None,
    planner_device: str = "cpu",
    window_summary_channel: str = "action_frequency",
    vlm_image_max_side: int = 672,
    save_view_dir: Optional[Path | str] = None,
    save_view_every: int = 1,
    mock: bool = False,
    print_every: int = 0,
    planner_stream_annotator: str = "train",
) -> Dict[str, Any]:
    records = load_index_parquet(index_parquet)
    if start_index > 0:
        records = records[start_index:]
    if limit > 0:
        records = records[:limit]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    save_view_path = Path(save_view_dir) if save_view_dir else None
    if save_view_path is not None:
        save_view_path.mkdir(parents=True, exist_ok=True)

    import torch
    from agent_system.view_planner.encoder import EventWindowSummarizer, MiniLMTextEncoder

    device = torch.device(planner_device)
    model = load_policy_model(Path(planner_checkpoint), device)
    text_encoder = MiniLMTextEncoder()
    summarizer = EventWindowSummarizer(window_size=8, output_dim=128, channel=window_summary_channel)
    compiler = OpticCompiler()
    env = Mind2WebReplayEnv(mind2web_data, records, history_length=history_length)

    episodes: List[Dict[str, Any]] = []
    steps: List[Dict[str, Any]] = []
    split_episodes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    split_steps: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    view_counts: Counter = Counter()
    start_time = time.time()

    for episode_idx, _record in enumerate(records):
        observation, info = env.reset(index=episode_idx)
        trajectory_id = str(info["trajectory_id"])
        split = str(info["split"])
        goal = str(env.current_task.get("confirmed_task") or "") if env.current_task else ""
        stream = EventStream(batch_size=1)
        expert_history: List[Dict[str, Any]] = []
        final_info: Optional[Dict[str, Any]] = None
        termination_reason: Optional[str] = None

        while True:
            current_info = env.current_info()
            step_idx = int(current_info["step_idx"])
            view_action, view_action_idx = predict_view_action(
                model,
                stream,
                observation,
                goal,
                summarizer,
                text_encoder,
                device,
            )
            view_action_dict = view_action_to_dict(view_action)
            view_counts[
                f"{view_action_idx}:{view_action_dict['tau']}/{view_action_dict['window']}/{view_action_dict['filter']}/{view_action_dict['gamma']}"
            ] += 1
            image, image_meta = render_planner_view(
                compiler,
                stream,
                view_action,
                observation,
                goal,
            )
            image_path = save_view_image(save_view_path, trajectory_id, step_idx, image, save_view_every)
            image_meta["path"] = image_path
            image_b64 = encode_image_base64(image, max_side=vlm_image_max_side)
            prompt_text = build_task_prompt_text(
                goal=goal,
                observation=observation,
                html_field=str(current_info["snapshot"].html_field_used),
                step_idx=step_idx,
                expert_history=expert_history,
                history_length=history_length,
                recent_trace_steps=recent_trace_steps,
                view_action=view_action_dict,
            )
            messages = build_task_messages(prompt_text, image_b64)
            input_tokens = token_counter(messages) if token_counter is not None else None
            remaining_context_budget = (
                int(max_context_length) - int(input_tokens) if input_tokens is not None else None
            )
            request_max_tokens = int(max_tokens)
            if remaining_context_budget is not None:
                request_max_tokens = min(int(max_tokens), int(remaining_context_budget))
                if remaining_context_budget <= 0 or request_max_tokens <= 0:
                    termination_reason = "context_budget_exhausted"
                    final_info = {
                        "trajectory_id": trajectory_id,
                        "split": split,
                        "step_idx": step_idx,
                        "gold_action": current_info["gold_action"],
                        "won": False,
                        "num_correct_steps": env.correct_steps,
                        "total_steps": len(env.current_steps),
                        "action_accuracy": env.correct_steps / len(env.current_steps) if env.current_steps else 0.0,
                    }
                    row = {
                        "trajectory_id": trajectory_id,
                        "split": split,
                        "step_idx": step_idx,
                        "observation": observation,
                        "prompt": prompt_text,
                        "response_text": "",
                        "parsed_action": None,
                        "gold_action": current_info["gold_action"],
                        "is_correct": False,
                        "parse_failed": False,
                        "invalid_ref": False,
                        "terminated_before_generation": True,
                        "termination_reason": termination_reason,
                        "input_tokens": input_tokens,
                        "remaining_context_budget": remaining_context_budget,
                        "view_action_idx": view_action_idx,
                        "view_action": view_action_dict,
                        "view_image_metadata": image_meta,
                    }
                    steps.append(row)
                    split_steps[split].append(row)
                    break

            if mock:
                parsed_action = _gold_mock_action(current_info)
                response_text = f"<action>{json.dumps(parsed_action, ensure_ascii=False)}</action>"
            else:
                if client is None:
                    raise ValueError("client is required unless mock=True")
                result = _chat_with_optional_stop(
                    client,
                    messages,
                    temperature=temperature,
                    max_tokens=request_max_tokens,
                    stop=["</action>"],
                )
                _require_chat_result(result, client)
                response_text = _response_text(result)
                parsed_action = parse_model_action(response_text)

            gold_action = dict(current_info["gold_action"])
            expert_action = _expert_action_for_step(env.current_task or {}, step_idx, gold_action)
            next_observation, reward, done, step_info = env.step(parsed_action)
            final_info = step_info
            result_observation = next_observation if next_observation else "(episode end)"
            expert_event = {
                "step_idx": step_idx,
                "observation": observation,
                "expert_action": expert_action,
                "result": result_observation,
            }
            expert_history.append(expert_event)
            _append_expert_event(
                stream,
                step_idx=step_idx,
                observation=observation,
                expert_action=expert_action,
                result=result_observation,
                annotator=phi_annotator,
            )

            row = {
                "trajectory_id": trajectory_id,
                "split": split,
                "step_idx": step_idx,
                "observation": observation,
                "prompt": prompt_text,
                "response_text": response_text,
                "parsed_action": parsed_action,
                "gold_action": step_info["gold_action"],
                "is_correct": bool(step_info["is_correct"]),
                "parse_failed": bool(step_info["parse_failed"]),
                "invalid_ref": bool(step_info["invalid_ref"]),
                "reward": float(reward),
                "done": bool(done),
                "won": bool(step_info["won"]),
                "match_mode": step_info.get("match_mode"),
                "input_tokens": input_tokens,
                "remaining_context_budget": remaining_context_budget,
                "terminated_before_generation": False,
                "termination_reason": None,
                "view_action_idx": view_action_idx,
                "view_action": view_action_dict,
                "view_image_metadata": image_meta,
            }
            steps.append(row)
            split_steps[split].append(row)

            if done:
                break
            observation = next_observation

        episode_row = {
            "trajectory_id": trajectory_id,
            "split": split,
            "won": bool(final_info.get("won", False)) if final_info else False,
            "num_correct_steps": int(final_info.get("num_correct_steps", 0)) if final_info else 0,
            "total_steps": int(final_info.get("total_steps", 0)) if final_info else 0,
            "action_accuracy": float(final_info.get("action_accuracy", 0.0)) if final_info else 0.0,
            "terminated_before_generation": termination_reason is not None,
            "termination_reason": termination_reason,
        }
        episodes.append(episode_row)
        split_episodes[split].append(episode_row)

        if print_every > 0 and (episode_idx + 1) % print_every == 0:
            partial = _metrics(episodes, steps)
            print(
                f"progress {episode_idx + 1}/{len(records)} "
                f"success={partial['success_rate']:.4f} "
                f"action_acc={partial['action_accuracy']:.4f}",
                flush=True,
            )

    report = {
        "model": getattr(client, "model_name", "mock" if mock else ""),
        "api_base": getattr(client, "api_base", ""),
        "planner_checkpoint": str(planner_checkpoint),
        "window_summary_channel": window_summary_channel,
        "planner_stream_annotator": planner_stream_annotator,
        "recent_trace_steps": recent_trace_steps,
        "recent_trace_location": "text_prompt_only",
        "save_view_dir": str(save_view_path or ""),
        "elapsed_sec": time.time() - start_time,
        "overall": _metrics(episodes, steps),
        "splits": {
            split: _metrics(split_episodes[split], split_steps[split])
            for split in sorted(split_episodes)
        },
        "view_action_distribution": dict(view_counts.most_common()),
        "phi_stats": phi_annotator.stats if phi_annotator is not None and hasattr(phi_annotator, "stats") else {},
    }
    write_json(output_path / "metrics.json", report)
    _write_jsonl(output_path / "episodes.jsonl", episodes)
    _write_jsonl(output_path / "steps.jsonl", steps)
    return report


def main() -> int:
    args = parse_args()
    if args.disable_recent_trace:
        args.recent_trace_steps = 0
    args.recent_trace_steps = max(0, int(args.recent_trace_steps))

    if args.phi_backend in {"api", "vllm"}:
        if not args.phi_api_base:
            args.phi_api_base = args.api_base
        if not args.phi_model_name:
            args.phi_model_name = args.qwen_model_path

    client: Optional[VLMModelClient] = None
    if not args.mock:
        client = VLMModelClient(api_base=args.api_base, model_name=args.model_name, timeout=args.timeout)
        validate_model_id(client, "main")
        args.model_name = client.model_name
        if args.phi_backend in {"api", "vllm"}:
            phi_client = VLMModelClient(api_base=args.phi_api_base, model_name=args.phi_model_name, timeout=args.phi_timeout)
            validate_model_id(phi_client, "phi")
            args.phi_model_name = phi_client.model_name

    phi_annotator, phi_enabled = _build_phi_annotator(args)
    if not phi_enabled:
        raise ValueError("Mind2Web planner evaluation requires phi structured event extraction")
    tokenizer_source = args.tokenizer_path or args.model_name
    token_counter = None if args.mock else build_chat_token_counter(tokenizer_source)

    print(f"Mind2Web data={args.mind2web_data}")
    print(f"Index parquet={args.index_parquet}")
    print(f"Planner checkpoint={args.planner_checkpoint}")
    print(f"Task model={args.model_name if not args.mock else 'mock'} @ {args.api_base}")
    print("Planner stream annotator=phi")
    print(f"Phi backend={args.phi_backend}")
    print(f"Recent trace steps={args.recent_trace_steps} (text prompt only)")
    if args.save_view_dir:
        print(f"Saving planner view PNGs to {args.save_view_dir} every {args.save_view_every} step(s)")

    report = run_evaluation(
        mind2web_data=args.mind2web_data,
        index_parquet=args.index_parquet,
        planner_checkpoint=args.planner_checkpoint,
        output_dir=args.output_dir,
        client=client,
        phi_annotator=phi_annotator,
        history_length=args.history_length,
        recent_trace_steps=args.recent_trace_steps,
        limit=args.limit,
        start_index=args.start_index,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_context_length=args.max_context_length,
        token_counter=token_counter,
        planner_device=args.planner_device,
        window_summary_channel=args.window_summary_channel,
        vlm_image_max_side=args.vlm_image_max_side,
        save_view_dir=args.save_view_dir,
        save_view_every=args.save_view_every,
        mock=args.mock,
        print_every=args.print_every,
        planner_stream_annotator="phi",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
