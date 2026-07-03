#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.environments.env_package.mind2web.data import load_index_parquet
from agent_system.environments.env_package.mind2web.replay_env import Mind2WebReplayEnv, parse_model_action
from scripts.evaluate_optical_view_vs_text_mind2web import VLMModelClient, validate_model_id, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate pure Qwen on Evolving-RL-style Mind2Web offline replay episodes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mind2web-data", type=Path, required=True)
    parser.add_argument("--index-parquet", type=Path, required=True)
    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--model-name", default="/home/Administrator/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-context-length", type=int, default=32768)
    parser.add_argument("--tokenizer-path", default="")
    parser.add_argument("--timeout", type=int, default=120)
    return parser.parse_args()


def _response_text(result: Mapping[str, Any]) -> str:
    choices = result.get("choices", []) if isinstance(result, Mapping) else []
    if not choices:
        return ""
    return str(choices[0].get("message", {}).get("content", "") or "")


def _require_chat_result(result: Mapping[str, Any], client: Any) -> None:
    choices = result.get("choices", []) if isinstance(result, Mapping) else []
    if choices:
        return
    error = result.get("error") if isinstance(result, Mapping) else None
    if isinstance(error, Mapping):
        message = str(error.get("message") or "unknown API error").strip()
        error_type = str(error.get("type") or "APIError").strip()
        error_code = error.get("code")
        detail = f"{error_type}"
        if error_code not in (None, ""):
            detail = f"{detail} {error_code}"
        raise RuntimeError(
            "Model API request failed from "
            f"{getattr(client, 'api_base', '<unknown-api>')} "
            f"for model {getattr(client, 'model_name', '<unknown-model>')}: "
            f"{detail}: {message}"
        )
    raise RuntimeError(
        "Model API request failed: empty response from "
        f"{getattr(client, 'api_base', '<unknown-api>')} "
        f"for model {getattr(client, 'model_name', '<unknown-model>')}. "
        "Please make sure the OpenAI-compatible server is running and reachable."
    )


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def _chat_with_optional_stop(
    client: Any,
    messages: List[Dict[str, Any]],
    *,
    temperature: float,
    max_tokens: int,
    stop: Optional[List[str]] = None,
) -> Mapping[str, Any]:
    try:
        return client.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
        )
    except TypeError as exc:
        if "stop" not in str(exc):
            raise
        return client.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )


def _message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if not isinstance(item, Mapping):
                continue
            if item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(part for part in parts if part)
    return str(content or "")


def build_chat_token_counter(model_path_or_name: str) -> Callable[[List[Dict[str, Any]]], int]:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Local context gating requires transformers so we can tokenize prompts before sending them."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(
        model_path_or_name,
        local_files_only=True,
    )

    def count_tokens(messages: List[Dict[str, Any]]) -> int:
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            text = "\n\n".join(_message_text(message) for message in messages if _message_text(message))
        encoded = tokenizer(text, add_special_tokens=False)
        input_ids = encoded["input_ids"]
        if input_ids and isinstance(input_ids[0], list):
            return len(input_ids[0])
        return len(input_ids)

    return count_tokens


def _aggregate_episode_metrics(episodes: List[Mapping[str, Any]], steps: List[Mapping[str, Any]]) -> Dict[str, Any]:
    episode_count = len(episodes)
    success_rate = sum(1.0 for episode in episodes if episode.get("won")) / episode_count if episode_count else 0.0
    action_accuracy = (
        sum(float(episode.get("action_accuracy", 0.0)) for episode in episodes) / episode_count if episode_count else 0.0
    )
    step_count = len(steps)
    parse_failed_rate = sum(1.0 for step in steps if step.get("parse_failed")) / step_count if step_count else 0.0
    invalid_ref_rate = sum(1.0 for step in steps if step.get("invalid_ref")) / step_count if step_count else 0.0
    return {
        "episodes": episode_count,
        "steps": step_count,
        "success_rate": success_rate,
        "action_accuracy": action_accuracy,
        "parse_failed_rate": parse_failed_rate,
        "invalid_ref_rate": invalid_ref_rate,
    }


def run_evaluation(
    mind2web_data: Path | str,
    index_parquet: Path | str,
    client: Any,
    output_dir: Path | str,
    history_length: int = 4,
    limit: int = 0,
    start_index: int = 0,
    temperature: float = 0.0,
    max_tokens: int = 256,
    max_context_length: int = 32768,
    token_counter: Optional[Callable[[List[Dict[str, Any]]], int]] = None,
) -> Dict[str, Any]:
    records = load_index_parquet(index_parquet)
    if start_index > 0:
        records = records[start_index:]
    if limit > 0:
        records = records[:limit]

    env = Mind2WebReplayEnv(mind2web_data, records, history_length=history_length)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    step_rows: List[Dict[str, Any]] = []
    episode_rows: List[Dict[str, Any]] = []
    split_to_episodes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    split_to_steps: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for index, record in enumerate(records):
        observation, info = env.reset(index=index)
        trajectory_id = str(info["trajectory_id"])
        split = str(info["split"])
        final_info: Optional[Dict[str, Any]] = None
        termination_reason: Optional[str] = None

        while True:
            messages = env.build_messages()
            prompt = env.build_prompt()
            input_tokens = token_counter(messages) if token_counter is not None else None
            remaining_context_budget = (
                int(max_context_length) - int(input_tokens) if input_tokens is not None else None
            )
            request_max_tokens = max_tokens
            if remaining_context_budget is not None:
                request_max_tokens = min(int(max_tokens), int(remaining_context_budget))
                if remaining_context_budget <= 0 or request_max_tokens <= 0:
                    termination_reason = "context_budget_exhausted"
                    current_info = env.current_info()
                    total_steps = len(env.current_steps)
                    final_info = {
                        "trajectory_id": trajectory_id,
                        "split": split,
                        "step_idx": current_info["step_idx"],
                        "predicted_action": None,
                        "gold_action": current_info["gold_action"],
                        "parse_failed": False,
                        "invalid_ref": False,
                        "is_correct": False,
                        "won": False,
                        "num_correct_steps": env.correct_steps,
                        "total_steps": total_steps,
                        "action_accuracy": env.correct_steps / total_steps if total_steps else 0.0,
                    }
                    row = {
                        "trajectory_id": trajectory_id,
                        "split": split,
                        "step_idx": final_info["step_idx"],
                        "observation": observation,
                        "prompt": prompt,
                        "response_text": "",
                        "parsed_action": None,
                        "gold_action": final_info["gold_action"],
                        "is_correct": False,
                        "parse_failed": False,
                        "invalid_ref": False,
                        "reward": 0.0,
                        "input_tokens": input_tokens,
                        "remaining_context_budget": remaining_context_budget,
                        "terminated_before_generation": True,
                        "termination_reason": termination_reason,
                    }
                    step_rows.append(row)
                    split_to_steps[split].append(row)
                    break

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
            next_observation, reward, done, step_info = env.step(parsed_action)

            row = {
                "trajectory_id": trajectory_id,
                "split": split,
                "step_idx": step_info["step_idx"],
                "observation": observation,
                "prompt": prompt,
                "response_text": response_text,
                "parsed_action": parsed_action,
                "gold_action": step_info["gold_action"],
                "is_correct": step_info["is_correct"],
                "parse_failed": step_info["parse_failed"],
                "invalid_ref": step_info["invalid_ref"],
                "reward": reward,
                "input_tokens": input_tokens,
                "remaining_context_budget": remaining_context_budget,
                "terminated_before_generation": False,
                "termination_reason": None,
            }
            step_rows.append(row)
            split_to_steps[split].append(row)

            final_info = step_info
            if done:
                break
            observation = next_observation

        episode_row = {
            "trajectory_id": trajectory_id,
            "split": split,
            "won": bool(final_info["won"]) if final_info else False,
            "num_correct_steps": int(final_info["num_correct_steps"]) if final_info else 0,
            "total_steps": int(final_info["total_steps"]) if final_info else 0,
            "action_accuracy": float(final_info["action_accuracy"]) if final_info else 0.0,
            "terminated_before_generation": termination_reason is not None,
            "termination_reason": termination_reason,
        }
        episode_rows.append(episode_row)
        split_to_episodes[split].append(episode_row)

    report = {
        "model": getattr(client, "model_name", ""),
        "api_base": getattr(client, "api_base", ""),
        "overall": _aggregate_episode_metrics(episode_rows, step_rows),
        "splits": {
            split: _aggregate_episode_metrics(split_to_episodes[split], split_to_steps[split])
            for split in sorted(split_to_episodes)
        },
    }

    write_json(output_path / "metrics.json", report)
    _write_jsonl(output_path / "episodes.jsonl", episode_rows)
    _write_jsonl(output_path / "steps.jsonl", step_rows)
    return report


def main() -> int:
    args = parse_args()
    tokenizer_source = args.tokenizer_path or args.model_name
    client = VLMModelClient(api_base=args.api_base, model_name=args.model_name, timeout=args.timeout)
    validate_model_id(client, "main")
    token_counter = build_chat_token_counter(tokenizer_source)
    report = run_evaluation(
        mind2web_data=args.mind2web_data,
        index_parquet=args.index_parquet,
        client=client,
        output_dir=args.output_dir,
        history_length=args.history_length,
        limit=args.limit,
        start_index=args.start_index,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_context_length=args.max_context_length,
        token_counter=token_counter,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
