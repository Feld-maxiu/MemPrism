#!/usr/bin/env python3
"""Generate EB-ALFRED D1 distillation records using a multimodal VLM teacher.

Reads trajectory JSONL files (produced by ``replay_eb_alfred_expert.py``),
builds an EventStream per trajectory, and for each decision step:

1. Loads the current observation image (and optional history images).
2. Builds the text prompt via the **unchanged** ``build_action_conditioned_view_teacher_prompt``
   from ``agent_system/view_planner/training/teacher.py``.
3. Sends images + prompt to a multimodal VLM (GPT-5.4 by default) via the
   OpenAI-compatible chat API.
4. Parses the teacher response into a dense 144-way ``q_T`` distribution.
5. Computes encoder features (MiniLM text embeddings) and structural action costs.
6. Saves a ``.pt`` file that ``train_memcompiler_view_planner.py`` can consume
   **without any modifications**.

Usage::

    python scripts/generate_eb_alfred_distill_records.py \
        --input data/eb_alfred_expert_trajectories.jsonl \
        --output data/eb_alfred_distill.pt \
        --model gpt-5.4 \
        --img-dir data/eb_alfred_expert_trajectories.images
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from agent_system.event_stream.annotator import EventAnnotator
from agent_system.event_stream.event_stream import EventStream
from agent_system.event_stream.events import RawEvent
from agent_system.view_compiler.view_types import (
    ALL_VIEW_ACTIONS,
    get_action_space_description,
    view_action_to_dict,
)
from agent_system.view_planner.encoder import (
    EventWindowSummarizer,
    GLOBAL_STATS_KEYS,
    MiniLMTextEncoder,
    extract_global_stats,
)
from agent_system.view_planner.training.bc_trainer import (
    lightweight_structural_action_costs,
)
from agent_system.view_planner.training.teacher import (
    TeacherActionScore,
    build_action_conditioned_view_teacher_prompt,
    normalize_teacher_distribution,
    teacher_distribution_to_dense,
    teacher_rationales_for_logging,
    teacher_top_actions,
    uniform_teacher_distribution,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate EB-ALFRED D1 distill records with multimodal teacher.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True,
                        help="Trajectory JSONL from replay_eb_alfred_expert.py.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output .pt file for train_memcompiler_view_planner.py.")
    parser.add_argument("--output-jsonl", type=Path, default=None,
                        help="Optional human-readable JSONL log of teacher decisions.")
    parser.add_argument("--img-dir", type=Path, default=None,
                        help="Directory containing saved observation images. "
                             "Defaults to <input>.images/")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.4"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--api-concurrency", type=int, default=4)
    parser.add_argument("--api-mode", choices=["chat", "responses"],
                        default=os.environ.get("OPENAI_API_MODE", "chat"),
                        help="OpenAI-compatible endpoint family to call.")
    parser.add_argument("--max-output-tokens", type=int, default=2048,
                        help="Maximum tokens requested from the teacher API when supported.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--teacher-temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--target-vlm-spec", default="{}")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--decision-stride", type=int, default=1)
    parser.add_argument("--max-steps-per-trajectory", type=int, default=None)
    parser.add_argument("--num-history-images", type=int, default=2,
                        help="Number of recent history images to send alongside the current observation.")
    parser.add_argument("--window-summary-channel", choices=["legacy", "action_frequency"],
                        default="legacy")
    parser.add_argument("--mock", action="store_true",
                        help="No API calls; emit deterministic mock labels.")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Multimodal chat client  (images + text → VLM)
# ---------------------------------------------------------------------------
def pil_to_base64(image: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


class MultimodalChatClient:
    """OpenAI-compatible client that sends images + text to a VLM."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 120.0,
        max_retries: int = 4,
        retry_sleep: float = 2.0,
        api_mode: str = "chat",
        max_output_tokens: int = 2048,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self.api_mode = api_mode
        self.max_output_tokens = max_output_tokens

    def chat(
        self,
        images: Sequence[Image.Image],
        prompt: str,
        temperature: float = 0.0,
    ) -> str:
        """Send images + text prompt to the VLM, return the response string."""
        if self.api_mode == "responses":
            endpoint, payload = self._build_responses_request(images, prompt, temperature)
        else:
            endpoint, payload = self._build_chat_request(images, prompt, temperature)

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                endpoint,
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                return self._extract_response_text(raw)
            except (urllib.error.HTTPError, urllib.error.URLError,
                    OSError, KeyError, json.JSONDecodeError, ValueError) as exc:
                last_error = self._augment_http_error(exc)
                if attempt >= self.max_retries:
                    break
                sleep_s = self.retry_sleep * (2 ** attempt) + random.random()
                time.sleep(sleep_s)
        raise RuntimeError(
            f"Multimodal {self.api_mode} failed after {self.max_retries} retries: {last_error}"
        ) from last_error

    def _build_chat_request(
        self,
        images: Sequence[Image.Image],
        prompt: str,
        temperature: float,
    ) -> Tuple[str, Dict[str, Any]]:
        content: List[Dict[str, Any]] = []
        for img in images:
            b64 = pil_to_base64(img)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        content.append({"type": "text", "text": prompt})
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": self.max_output_tokens,
        }
        if not self.model.startswith("gpt-5"):
            payload["temperature"] = temperature
        return f"{self.base_url}/chat/completions", payload

    def _build_responses_request(
        self,
        images: Sequence[Image.Image],
        prompt: str,
        temperature: float,
    ) -> Tuple[str, Dict[str, Any]]:
        content: List[Dict[str, Any]] = []
        for img in images:
            b64 = pil_to_base64(img)
            content.append({
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{b64}",
            })
        content.append({"type": "input_text", "text": prompt})
        payload: Dict[str, Any] = {
            "model": self.model,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": self.max_output_tokens,
            "stream": False,
        }
        if not self.model.startswith("gpt-5"):
            payload["temperature"] = temperature
        return f"{self.base_url}/responses", payload

    def _extract_response_text(self, raw: str) -> str:
        if self.api_mode == "chat":
            data = json.loads(raw)
            return data["choices"][0]["message"]["content"]
        if raw.lstrip().startswith("data:"):
            return self._extract_sse_response_text(raw)
        data = json.loads(raw)
        return self._extract_responses_json_text(data)

    def _extract_sse_response_text(self, raw: str) -> str:
        deltas: List[str] = []
        completed_response: Optional[Dict[str, Any]] = None
        for line in raw.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                continue
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            event_type = event.get("type")
            if event_type in {"response.output_text.delta", "response.refusal.delta"}:
                delta = event.get("delta")
                if isinstance(delta, str):
                    deltas.append(delta)
            elif event_type in {"response.output_text.done", "response.refusal.done"}:
                text = event.get("text")
                if isinstance(text, str):
                    deltas.append(text)
            elif event_type == "response.completed":
                response = event.get("response")
                if isinstance(response, dict):
                    completed_response = response
            choices = event.get("choices")
            if isinstance(choices, list):
                for choice in choices:
                    delta = choice.get("delta", {}) if isinstance(choice, dict) else {}
                    content = delta.get("content") if isinstance(delta, dict) else None
                    if isinstance(content, str):
                        deltas.append(content)
        if deltas:
            return "".join(deltas)
        if completed_response is not None:
            return self._extract_responses_json_text(completed_response)
        raise ValueError("Responses API returned SSE without text output")

    def _extract_responses_json_text(self, data: Dict[str, Any]) -> str:
        output_text = data.get("output_text")
        if isinstance(output_text, str) and output_text.strip():
            return output_text
        pieces: List[str] = []
        for item in data.get("output", []) or []:
            if not isinstance(item, dict):
                continue
            for content in item.get("content", []) or []:
                if not isinstance(content, dict):
                    continue
                text = content.get("text")
                if isinstance(text, str):
                    pieces.append(text)
        if pieces:
            return "".join(pieces)
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {})
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                return content
        raise ValueError(f"Responses API returned no text output: {str(data)[:500]}")

    def _augment_http_error(self, exc: BaseException) -> BaseException:
        if not isinstance(exc, urllib.error.HTTPError):
            return exc
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
        except Exception:
            detail = ""
        return RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}")


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------
def extract_json_object(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        lines = [l for l in text.splitlines() if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Could not parse JSON from model output: {text[:500]}")


def load_jsonl(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Encoder feature builders
# ---------------------------------------------------------------------------
def global_stats_tensor(stream: EventStream) -> torch.Tensor:
    stats = extract_global_stats(stream)
    return torch.tensor(
        [float(stats.get(k, 0.0)) for k in GLOBAL_STATS_KEYS],
        dtype=torch.float32,
    )


def make_encoder_features(
    observation_text: str,
    goal: str,
    stream: EventStream,
    text_encoder: MiniLMTextEncoder,
    summarizer: EventWindowSummarizer,
) -> Dict[str, torch.Tensor]:
    return {
        "obs_embed": text_encoder.encode(observation_text),
        "goal_embed": text_encoder.encode(goal),
        "window_summary": summarizer.summarize(stream),
        "global_stats": global_stats_tensor(stream),
    }


# ---------------------------------------------------------------------------
# Decision record builder
# ---------------------------------------------------------------------------
def event_from_step(step: Mapping, step_idx: int) -> RawEvent:
    """Build a RawEvent from one trajectory step dict."""
    metadata: Dict[str, Any] = {
        "step_idx": step_idx,
        "timestamp": float(step_idx),
        "task_goal": step.get("goal", ""),
    }
    return RawEvent(
        o_t=step.get("observation", ""),
        a_t=step.get("action", ""),
        y_t=step.get("result", ""),
        r_t=float(step.get("reward", 0.0)),
        m_t=metadata,
    )


def build_event_stream(prior_steps: List[Dict]) -> EventStream:
    """Build an EventStream from a list of prior trajectory steps."""
    stream = EventStream(batch_size=1)
    annotator = EventAnnotator()  # rule-only, deterministic
    for i, step in enumerate(prior_steps):
        raw = event_from_step(step, i)
        structured = annotator(raw)
        stream.append(raw, structured, env_idx=0)
    return stream


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------
def process_trajectory(
    traj: Dict,
    args: argparse.Namespace,
    client: Optional[MultimodalChatClient],
    text_encoder: MiniLMTextEncoder,
    summarizer: EventWindowSummarizer,
) -> List[Dict]:
    """Process one trajectory into a list of distill records."""
    goal = traj.get("goal", "")
    traj_id = traj.get("trajectory_id", "unknown")
    steps = traj.get("steps", [])
    if not steps:
        return []

    max_steps = len(steps)
    if args.max_steps_per_trajectory is not None:
        max_steps = min(max_steps, args.max_steps_per_trajectory)

    target_vlm_spec = json.loads(args.target_vlm_spec)
    action_space_desc = get_action_space_description()

    img_dir = args.img_dir or Path(args.input).with_suffix(".images")
    step_items: List[Dict[str, Any]] = []
    for step_idx in range(0, max_steps, max(1, args.decision_stride)):
        step = steps[step_idx]
        prior_steps = steps[:step_idx]

        # 1. Build EventStream from prior steps
        stream = build_event_stream(prior_steps)

        # 2. Load images: current + recent history
        images: List[Image.Image] = []

        # Current observation image
        image_path = step.get("image_path")
        if image_path and os.path.exists(image_path):
            images.append(Image.open(image_path).convert("RGB"))
        elif img_dir.exists():
            fname = f"{traj_id}_step_{step_idx:04d}.png"
            alt_path = img_dir / fname
            if alt_path.exists():
                images.append(Image.open(alt_path).convert("RGB"))

        # History images
        for h in range(1, min(args.num_history_images, step_idx) + 1):
            hist_step = steps[step_idx - h]
            hist_path = hist_step.get("image_path")
            if hist_path and os.path.exists(hist_path):
                images.append(Image.open(hist_path).convert("RGB"))

        # 3. Reference action = the action taken at this step
        reference_action = {
            "action_type": step.get("action", ""),
            "target": "",
            "value": None,
        }

        # 4. Build teacher prompt (text only — unchanged from teacher.py)
        event_text = _stream_to_text(prior_steps)
        teacher_prompt = build_action_conditioned_view_teacher_prompt(
            observation=step.get("observation", ""),
            goal=goal,
            event_stream=event_text,
            reference_next_action=reference_action,
            target_vlm_spec=target_vlm_spec,
            action_space_description=action_space_desc,
            top_k=args.top_k,
        )

        step_items.append({
            "step_idx": step_idx,
            "step": step,
            "stream": stream,
            "images": images,
            "teacher_prompt": teacher_prompt,
            "reference_action": reference_action,
        })

    def call_teacher(item: Mapping[str, Any]) -> List[TeacherActionScore]:
        step_idx = int(item["step_idx"])
        if args.mock or client is None:
            return uniform_teacher_distribution()[: args.top_k]
        try:
            response = client.chat(
                item["images"], item["teacher_prompt"],
                temperature=args.teacher_temperature,
            )
            raw = extract_json_object(response)
            return normalize_teacher_distribution(raw, top_k=args.top_k)
        except Exception as exc:
            print(f"  [WARN] Teacher call failed at step {step_idx}: {exc}", flush=True)
            return uniform_teacher_distribution()[: args.top_k]

    max_workers = max(1, int(args.api_concurrency))
    if args.mock or client is None or max_workers == 1:
        teacher_dists = [call_teacher(item) for item in step_items]
    else:
        print(
            f"  Teacher calls: {len(step_items)} decisions, "
            f"api_concurrency={max_workers}",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            teacher_dists = list(executor.map(call_teacher, step_items))

    records: List[Dict] = []
    for item, teacher_dist in zip(step_items, teacher_dists):
        step_idx = int(item["step_idx"])
        step = item["step"]
        stream = item["stream"]
        reference_action = item["reference_action"]
        images = item["images"]

        # 6. Build encoder features
        features = make_encoder_features(
            observation_text=step.get("observation", ""),
            goal=goal,
            stream=stream,
            text_encoder=text_encoder,
            summarizer=summarizer,
        )

        # 7. Compute action costs
        costs = lightweight_structural_action_costs(stream).tolist()

        # 8. Assemble record
        records.append({
            "sample_id": f"{traj_id}:{step_idx}",
            "trajectory_id": traj_id,
            "step_idx": step_idx,
            "obs_embed": features["obs_embed"],
            "goal_embed": features["goal_embed"],
            "window_summary": features["window_summary"],
            "global_stats": features["global_stats"],
            "q_T": teacher_distribution_to_dense(teacher_dist),
            "action_costs": torch.tensor(costs, dtype=torch.float32),
            "teacher_top_actions": [
                {"a_view": view_action_to_dict(action)}
                for action in teacher_top_actions(teacher_dist, k=min(3, args.top_k))
            ],
            "rationales_for_logging": teacher_rationales_for_logging(teacher_dist),
            "reference_next_action": reference_action,
            "num_images_sent": len(images),
        })

    return records


def _stream_to_text(steps: List[Dict], max_chars: int = 12000) -> str:
    """Convert prior steps to a compact text representation for the teacher prompt."""
    lines = []
    for i, step in enumerate(steps):
        obs = step.get("observation", "")
        action = step.get("action", "")
        result = step.get("result", "")
        lines.append(f"[{i}] obs={obs!r}\n    action={action!r}\n    result={result!r}")
    text = "\n".join(lines)
    if len(text) > max_chars:
        return text[-max_chars:]
    return text


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> int:
    args = parse_args()
    random.seed(args.seed)

    # Load trajectories
    trajectories = load_jsonl(args.input)
    if args.limit:
        trajectories = trajectories[:args.limit]
    print(f"Loaded {len(trajectories)} trajectories from {args.input}")

    # Setup teacher client
    api_key = os.environ.get(args.api_key_env, "dummy")
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL",
                                                "https://api.openai.com/v1")
    client: Optional[MultimodalChatClient] = None
    if not args.mock:
        client = MultimodalChatClient(
            base_url=base_url,
            api_key=api_key,
            model=args.model,
            timeout=args.timeout,
            max_retries=args.max_retries,
            retry_sleep=args.retry_sleep,
            api_mode=args.api_mode,
            max_output_tokens=args.max_output_tokens,
        )

    # Setup encoder
    text_encoder = MiniLMTextEncoder()
    summarizer = EventWindowSummarizer(
        window_size=16,
        output_dim=128,
        channel=args.window_summary_channel,
    )

    # Process
    all_records: List[Dict] = []
    log_entries: List[Dict] = []

    for i, traj in enumerate(trajectories):
        traj_id = traj.get("trajectory_id", f"traj_{i}")
        print(f"[{i+1}/{len(trajectories)}] {traj_id} "
              f"({len(traj.get('steps', []))} steps)")

        records = process_trajectory(
            traj, args, client, text_encoder, summarizer,
        )
        all_records.extend(records)
        print(f"  → {len(records)} decision records")

        if args.output_jsonl:
            for r in records:
                log = {k: v for k, v in r.items()
                       if not isinstance(v, torch.Tensor)}
                log["_trajectory_id"] = traj_id
                log_entries.append(log)

    print(f"\nTotal: {len(all_records)} decision records from "
          f"{len(trajectories)} trajectories")

    # Save
    torch.save({
        "distill_records": all_records,
        "metadata": {
            "model": args.model,
            "api_mode": args.api_mode,
            "base_url": base_url,
            "top_k": args.top_k,
            "temperature": args.teacher_temperature,
            "num_trajectories": len(trajectories),
            "num_decisions": len(all_records),
            "source": str(args.input),
        },
    }, args.output)
    print(f"Saved distill records to {args.output}")

    if args.output_jsonl:
        with open(args.output_jsonl, "w", encoding="utf-8") as f:
            for entry in log_entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"Saved human-readable log to {args.output_jsonl}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
