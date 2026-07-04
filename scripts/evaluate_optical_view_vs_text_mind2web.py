#!/usr/bin/env python3
"""
Compare plain text vs optical-view-augmented input for Mind2Web action prediction.

Two conditions evaluated side-by-side on the same decision points:
  Condition A: text-only  (observation + goal + event stream)
  Condition B: text + rendered reference candidate view images

Structured event extraction (phi) uses a local Qwen3-VL-2B-Instruct model.
The downstream evaluator still uses the main comparison model specified by
`--model-name`.

Usage:
  # 1. Start vLLM server
  vllm serve /home/Administrator/models/Qwen3-VL-8B-Instruct --port 8000

  # 2. Run evaluation
  python scripts/evaluate_optical_view_vs_text_mind2web.py \
    --trajectory-path data/memcompiler/reference_policy_mind2web_325.jsonl \
    --distill-path logs/memcompiler/mind2web_distill_325.jsonl \
    --api-base http://localhost:8000/v1 \
    --model-name Qwen3-VL-8B-Instruct \
    --phi-backend qwen \
    --qwen-model-path /home/Administrator/models/Qwen3-VL-2B-Instruct \
    --limit 50 \
    --output results/mind2web_text_vs_view.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import urllib.request
import urllib.error

from PIL import Image

try:
    from recent_trace_rendering import (
        build_recent_trace_records,
        render_recent_trace_image,
        stack_recent_trace_on_view,
    )
except ImportError:
    from scripts.recent_trace_rendering import (
        build_recent_trace_records,
        render_recent_trace_image,
        stack_recent_trace_on_view,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_observation(o_t) -> Dict[str, Any]:
    if isinstance(o_t, str):
        try:
            return json.loads(o_t)
        except Exception:
            return {}
    return o_t or {}


def strip_html_tags(html: str, max_len: int = 500) -> str:
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_len]


def extract_backend_node_id(target: str) -> Optional[str]:
    """Extract the numeric backend_node_id from a target string like 'a 12345'."""
    m = re.search(r'\b(\d{3,})\b', str(target))
    return m.group(1) if m else None


def build_candidate_options(obs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Merge positive and negative candidates into a labeled list."""
    candidates = []
    positives = obs.get("positive_candidates", []) or []
    negatives = obs.get("negative_candidates", []) or []

    for c in positives:
        c = dict(c) if isinstance(c, dict) else {}
        c["_is_positive"] = True
        candidates.append(c)

    for c in negatives:
        c = dict(c) if isinstance(c, dict) else {}
        c["_is_positive"] = False
        candidates.append(c)

    return candidates


def format_candidate_text(c: Dict[str, Any], label: str) -> str:
    tag = c.get("tag", "?")
    node_id = c.get("backend_node_id", "?")
    text = strip_html_tags(c.get("snippet", ""), max_len=120)

    is_pos = c.get("_is_positive", True)
    is_orig = c.get("is_original_target", False)
    is_top = c.get("is_top_level_target", False)

    markers = []
    if is_pos:
        markers.append("POS")
    if is_orig:
        markers.append("ORIG")
    if is_top:
        markers.append("TOP")

    marker_str = (" [" + ", ".join(markers) + "]") if markers else ""
    return f"{label}. <{tag} id={node_id}>{marker_str} | {text}"


CHOSEN_CANDIDATE_STR_TEMPLATE = (
    "<{tag} id={backend_node_id}>\n"
    "  attributes: {attributes}\n"
    "  snippet:   {snippet}"
)


def format_full_candidate(c: Dict[str, Any], label: str) -> str:
    tag = c.get("tag", "?")
    node_id = c.get("backend_node_id", "?")
    attrs_str = c.get("attributes", "")
    snippet_text = (c.get("snippet") or "").strip()

    if isinstance(attrs_str, str) and attrs_str.strip():
        try:
            parsed = json.loads(attrs_str)
            entries_str = ", ".join(f"{k}={v}" for k, v in parsed.items())
            attrs_str = entries_str
        except Exception:
            pass

    return f"{label}. {CHOSEN_CANDIDATE_STR_TEMPLATE.format(tag=tag, backend_node_id=node_id, attributes=attrs_str, snippet=snippet_text)}"


def format_operation_hint(obs: Dict[str, Any]) -> str:
    hint = obs.get("operation_hint") or {}
    if isinstance(hint, str):
        try:
            hint = json.loads(hint)
        except Exception:
            hint = {}
    if not hint:
        return ""
    op = hint.get("op") or hint.get("original_op") or ""
    val = hint.get("value") or ""
    if op:
        return f"  operation_hint: {op}" + (f" value={val}" if val else "")
    return ""


def format_html_snippets(obs: Dict[str, Any], max_snippets: int = 8) -> str:
    ctx_items = obs.get("html_context") or []
    if not ctx_items:
        return "(no page context available)"

    parts = []
    for item in ctx_items[:max_snippets]:
        node_id = item.get("backend_node_id", "?")
        snippet = (item.get("snippet") or "").strip()
        parts.append(f"<!-- snippet around id={node_id} -->\n{snippet}")

    more = len(ctx_items) - max_snippets
    if more > 0:
        parts.append(f"  ... and {more} more context snippets")

    return "\n".join(parts)


def format_event_history(steps: List[Dict[str, Any]], current_step: int) -> str:
    """Format the interaction history up to the current step."""
    if current_step == 0 or not steps:
        return "(no previous actions)"

    lines = []
    start = max(0, current_step - 1)
    for i in range(start, current_step):
        s = steps[i]
        a_t = s.get("a_t") or s.get("reference_next_action")
        if isinstance(a_t, str):
            try:
                a_t = json.loads(a_t)
            except Exception:
                pass

        o_t = s.get("o_t", "")
        y_t = s.get("y_t", "")

        if not isinstance(o_t, str):
            o_t = json.dumps(o_t, ensure_ascii=False)
        if not isinstance(a_t, str):
            a_t = json.dumps(a_t, ensure_ascii=False)
        if not isinstance(y_t, str):
            y_t = json.dumps(y_t, ensure_ascii=False)

        MAX_LEN = 4096
        if len(o_t) > MAX_LEN:
            o_t = o_t[:MAX_LEN] + "..."
        if len(a_t) > MAX_LEN:
            a_t = a_t[:MAX_LEN] + "..."
        if len(y_t) > MAX_LEN:
            y_t = y_t[:MAX_LEN] + "..."

        lines.append(
            f"Step {i}:\n"
            f"o_t: {o_t}\n"
            f"a_t: {a_t}\n"
            f"y_t: {y_t}"
        )

    return "\n\n".join(lines)


def build_text_prompt(
    goal: str,
    obs: Dict[str, Any],
    steps: List[Dict[str, Any]],
    step_idx: int,
    candidates: List[Dict[str, Any]],
    include_history: bool = True,
    current_obs_raw: str = "",
) -> str:
    candidate_lines = []
    for idx, c in enumerate(candidates):
        label = chr(ord("A") + idx) if idx < 26 else f"C{idx}"
        candidate_lines.append(format_full_candidate(c, label))

    candidate_text = "\n".join(candidate_lines)
    snippets_text = format_html_snippets(obs)
    op_hint = format_operation_hint(obs)

    if include_history:
        history_text = format_event_history(steps, step_idx)
        history_section = f"""## Interaction History (Text)
{history_text}
"""
    else:
        history_section = "## Interaction History (Optical View)\nSee the rendered optical view image below for the interaction history.\n"

    current_obs_section = ""
    if current_obs_raw:
        obs_truncated = current_obs_raw
        if not isinstance(obs_truncated, str):
            obs_truncated = json.dumps(obs_truncated, ensure_ascii=False, default=str)
        if len(obs_truncated) > 4096:
            obs_truncated = obs_truncated[:4096] + "..."
        current_obs_section = f"""## Current Page Observation (Raw)
{obs_truncated}

"""

    prompt = f"""You are a web agent. You need to predict the next action to take on a web page.

## Task Goal
{goal}

## Current Page Context
{snippets_text}

{op_hint}

{current_obs_section}{history_section}
## Candidate Elements (choose one)
{candidate_text}

## Instructions
Choose the element you should interact with next, and specify the action type.

Respond with a JSON object only:
{{"action_type": "click|type|select", "candidate": "A", "value": null}}

- "action_type": "click" for most interactions, "type" for text input, "select" for dropdown
- "candidate": the letter label of the chosen element
- "value": the text to type (only for type actions) or option to select (only for select actions)

Predict the next action:
"""
    return prompt


# ---------------------------------------------------------------------------
# Phi / structured event extraction
# ---------------------------------------------------------------------------

def _load_qwen_phi_model_fn(model_path: str, max_new_tokens: int = 256):
    """Load a local Qwen model as phi(prompt)->JSON text without downloading."""
    if not model_path:
        raise ValueError("--qwen-model-path is required when --phi-backend qwen")
    if not os.path.exists(model_path):
        raise ValueError(f"Qwen model path does not exist: {model_path}")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Qwen backend requires local torch and transformers installs."
        ) from exc

    config_path = os.path.join(model_path, "config.json")
    is_vl_model = False
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            model_type = config.get("model_type", "")
            is_vl_model = "vl" in model_type.lower() or "vision" in model_type.lower()
        except Exception:
            pass

    if is_vl_model:
        try:
            from transformers import Qwen3VLForConditionalGeneration
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path,
                local_files_only=True,
                dtype="auto",
                device_map="auto",
                trust_remote_code=True,
            )
            processor = AutoProcessor.from_pretrained(
                model_path,
                local_files_only=True,
                trust_remote_code=True,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Qwen3-VL model detected but transformers does not support it."
            ) from exc
        model.eval()
        if hasattr(model, "generation_config"):
            model.generation_config.do_sample = False
            for key in ("temperature", "top_p", "top_k"):
                if hasattr(model.generation_config, key):
                    setattr(model.generation_config, key, None)

        def model_fn(prompt: str) -> str:
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            try:
                inputs = inputs.to(model.device)
            except Exception:
                pass
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            input_len = inputs["input_ids"].shape[-1]
            generated_ids = outputs[0][input_len:]
            return processor.decode(generated_ids, skip_special_tokens=True)

        return model_fn

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    if hasattr(model, "generation_config"):
        model.generation_config.do_sample = False
        for key in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, key):
                setattr(model.generation_config, key, None)

    def model_fn(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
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
            text = prompt
        inputs = tokenizer(text, return_tensors="pt")
        try:
            inputs = inputs.to(model.device)
        except Exception:
            pass
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        input_len = inputs["input_ids"].shape[-1]
        return tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)

    return model_fn


def _load_phi_api_model_fn(
    api_base: str,
    model_name: str,
    timeout: int = 120,
    max_new_tokens: int = 256,
):
    """Call an OpenAI-compatible endpoint for phi(prompt)->JSON text."""
    if not api_base:
        raise ValueError("--phi-api-base is required when --phi-backend api/vllm")
    if not model_name:
        raise ValueError("--phi-model-name is required when --phi-backend api/vllm")

    url = f"{api_base.rstrip('/')}/chat/completions"

    def model_fn(prompt: str) -> str:
        payload = json.dumps({
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_new_tokens,
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices", [])
        if not choices:
            return ""
        return choices[0].get("message", {}).get("content", "")

    return model_fn


def _build_phi_annotator(args: argparse.Namespace):
    """Create the structured-data annotator used for raw Mind2Web streams."""
    from agent_system.event_stream.annotator import EventAnnotator

    if args.phi_backend == "none":
        return EventAnnotator(), False
    if args.phi_backend == "qwen":
        model_fn = _load_qwen_phi_model_fn(args.qwen_model_path, args.phi_max_new_tokens)
        return EventAnnotator(
            model_fn=model_fn,
            model_first=True,
            model_input="prompt",
            prompt_profile="mind2web",
            invalid_log_path="results/phi_invalid_samples.jsonl",
        ), True
    if args.phi_backend in {"api", "vllm"}:
        model_fn = _load_phi_api_model_fn(
            api_base=args.phi_api_base,
            model_name=args.phi_model_name,
            timeout=args.phi_timeout,
            max_new_tokens=args.phi_max_new_tokens,
        )
        return EventAnnotator(
            model_fn=model_fn,
            model_first=True,
            model_input="prompt",
            prompt_profile="mind2web",
            invalid_log_path="results/phi_invalid_samples.jsonl",
        ), True
    raise ValueError(f"Unsupported phi backend: {args.phi_backend}")


# ---------------------------------------------------------------------------
# View rendering
# ---------------------------------------------------------------------------

def build_view_action_from_dict(data: Dict[str, Any]) -> Any:
    """Construct a ViewAction from a teacher_top_actions entry dict."""
    from agent_system.view_compiler.view_types import (
        ViewAction,
        ViewScope,
        ViewType,
        TimeWindow,
        OutcomeFilter,
        Granularity,
        view_action_from_dict,
    )
    return view_action_from_dict(data)


def _append_step_to_stream(
    stream: Any,
    step: Dict[str, Any],
    event_idx: int,
    annotator: Optional[Any] = None,
) -> None:
    """Append a single Mind2Web step into an EventStream."""
    from agent_system.event_stream.mind2web_phi_input import build_mind2web_phi_event, is_mind2web_phi_event

    a_t = step.get("a_t") or step.get("reference_next_action")
    if isinstance(a_t, dict):
        a_t = json.dumps(a_t, ensure_ascii=False)
    elif a_t is None:
        a_t = ""

    action_label = a_t
    entity_hint = ""
    action_meta = {}
    try:
        parsed_action = json.loads(a_t) if isinstance(a_t, str) else a_t
        if isinstance(parsed_action, dict):
            action_type = parsed_action.get("action_type") or parsed_action.get("op") or parsed_action.get("type")
            target = parsed_action.get("target") or parsed_action.get("element") or parsed_action.get("candidate")
            if action_type not in (None, ""):
                action_meta["action_type"] = str(action_type).strip().lower()
            if target not in (None, ""):
                action_meta["target"] = str(target).strip()
            parts = [
                str(action_type or "action"),
                str(target or ""),
            ]
            entity_hint = str(target or "")
            value = parsed_action.get("value")
            if value not in (None, ""):
                action_meta["value"] = str(value)
                parts.append(f"value={value}")
            action_label = " ".join(part for part in parts if part).strip()
    except Exception:
        action_label = str(a_t)

    y_t = step.get("y_t")
    if y_t is None:
        y_t = ""
    elif not isinstance(y_t, str):
        y_t = str(y_t)

    obs_text = step.get("o_t")
    if obs_text is None:
        obs_text = ""
    elif not isinstance(obs_text, str):
        obs_text = json.dumps(obs_text, ensure_ascii=False)

    r_t = step.get("r_t")
    after_observation_raw = step.get("after_observation") or step.get("next_o_t") or step.get("after_o_t")
    after_observation = after_observation_raw
    if after_observation is not None and not isinstance(after_observation, str):
        after_observation = json.dumps(after_observation, ensure_ascii=False)

    phi_event = step.get("mind2web_phi_event")
    if not is_mind2web_phi_event(phi_event) and after_observation_raw is not None:
        phi_event = build_mind2web_phi_event(
            before_observation=step,
            action=a_t,
            after_observation=after_observation_raw,
        )

    metadata = {
        **action_meta,
        "timestamp": float(event_idx),
        "step_idx": event_idx,
        "action_label": action_label,
        "entity_hint": entity_hint,
        "dataset": "mind2web",
        "interaction_delta": True,
    }
    if is_mind2web_phi_event(phi_event):
        metadata["mind2web_phi_event"] = phi_event

    record = {
        "o_t": [obs_text],
        "a_t": [a_t],
        "y_t": [y_t],
        "r_t": [r_t],
        "m_t": [metadata],
    }
    stream.store(record, annotator=annotator)


def build_event_stream_from_prefix(
    steps: List[Dict[str, Any]],
    step_idx: int,
    annotator: Optional[Any] = None,
) -> Any:
    """Build an EventStream containing events up to (but not including) step_idx."""
    from agent_system.event_stream.event_stream import EventStream
    from agent_system.event_stream.annotator import EventAnnotator

    stream = EventStream(batch_size=1)
    annotator = annotator or EventAnnotator()

    for i in range(step_idx):
        step = dict(steps[i])
        if "after_observation" not in step and i + 1 < len(steps):
            step["after_observation"] = steps[i + 1]
        _append_step_to_stream(stream, step, i, annotator=annotator)

    return stream


def render_view_image(
    stream: Any,
    view_action_entry: Dict[str, Any],
    goal: str = "",
    obs_text: str = "",
    compiler: Any = None,
) -> Optional[Image.Image]:
    """Render a single view action as a PIL Image."""
    if compiler is None:
        from agent_system.view_compiler.compiler import OpticCompiler
        compiler = OpticCompiler()

    try:
        a_view = view_action_entry.get("a_view", view_action_entry)
        view_action = build_view_action_from_dict(a_view)
        image = compiler.compile(
            stream=stream,
            view_action=view_action,
            env_idx=0,
            observation=obs_text if obs_text else None,
            task_goal=goal if goal else None,
        )
        return image
    except Exception as e:
        print(f"  [WARN] render failed for {view_action_entry}: {e}", file=sys.stderr)
        return None


def render_view_image_with_data(
    stream: Any,
    view_action_entry: Dict[str, Any],
    goal: str = "",
    obs_text: str = "",
    compiler: Any = None,
) -> Tuple[Optional[Image.Image], Optional[Any]]:
    """Render a view and return its intermediate struct for diagnostics/filtering."""
    if compiler is None:
        from agent_system.view_compiler.compiler import OpticCompiler
        compiler = OpticCompiler()

    try:
        a_view = view_action_entry.get("a_view", view_action_entry)
        view_action = build_view_action_from_dict(a_view)
        image, data = compiler.compile_with_data(
            stream=stream,
            view_action=view_action,
            env_idx=0,
            observation=obs_text if obs_text else None,
            task_goal=goal if goal else None,
        )
        return image, data
    except Exception as e:
        print(f"  [WARN] render failed for {view_action_entry}: {e}", file=sys.stderr)
        return None, None


def resize_image_for_vlm(image: Image.Image, max_side: Optional[int] = None) -> Image.Image:
    """Downscale an image for VLM input while preserving aspect ratio."""
    if not max_side or max_side <= 0:
        return image
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    resampling = getattr(Image, "Resampling", Image)
    return image.resize(new_size, resampling.LANCZOS)


def encode_image_base64(image: Image.Image, fmt: str = "PNG", max_side: Optional[int] = None) -> str:
    if max_side is not None:
        image = resize_image_for_vlm(image, max_side=max_side)
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def collect_image_metadata(
    image: Image.Image,
    *,
    source: str,
    view_type: str = "",
    original_size: Optional[Tuple[int, int]] = None,
    trace_size: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Small JSON-safe metadata block for failure artifact triage."""
    meta: Dict[str, Any] = {
        "source": source,
        "view_type": view_type,
        "final_width": image.width,
        "final_height": image.height,
    }
    if original_size is not None:
        meta["original_width"] = original_size[0]
        meta["original_height"] = original_size[1]
    if trace_size is not None:
        meta["recent_trace_width"] = trace_size[0]
        meta["recent_trace_height"] = trace_size[1]
    for key in ("state_table_band_count", "state_table_max_width", "state_table_steps_per_band"):
        if key in image.info:
            meta[key] = image.info[key]
    return meta


def make_json_safe(payload: Any) -> Any:
    if payload is None or isinstance(payload, (bool, int, float, str)):
        return payload
    if isinstance(payload, Path):
        return str(payload)
    if isinstance(payload, dict):
        return {str(k): make_json_safe(v) for k, v in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [make_json_safe(v) for v in payload]
    if isinstance(payload, set):
        return [make_json_safe(v) for v in sorted(payload, key=str)]

    tolist = getattr(payload, "tolist", None)
    if callable(tolist):
        try:
            return make_json_safe(tolist())
        except Exception:
            pass

    if hasattr(payload, "item"):
        try:
            return make_json_safe(payload.item())
        except Exception:
            pass

    return str(payload)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(make_json_safe(payload), f, ensure_ascii=False, indent=2)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def safe_slug(text: Any, max_len: int = 48) -> str:
    value = "" if text is None else str(text)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    value = re.sub(r"_+", "_", value).strip("._")
    return (value or "sample")[:max_len]


def select_view_actions_for_decision(
    *,
    view_source: str,
    distill_record: Mapping[str, Any],
    decision_point: Dict[str, Any],
    planner_predictor: Optional[Callable[[Dict[str, Any]], Tuple[Mapping[str, Any], int]]] = None,
) -> List[Dict[str, Any]]:
    """Select view actions either from Step-B teacher records or a trained planner."""

    if view_source == "teacher":
        return list(distill_record.get("teacher_top_actions") or [])
    if view_source != "planner":
        raise ValueError(f"Unsupported view source: {view_source}")
    if planner_predictor is None:
        raise ValueError("view_source=planner requires a planner predictor")

    planner_action, action_idx = planner_predictor(decision_point)
    a_view = dict(planner_action.get("a_view", planner_action))
    return [{
        "a_view": a_view,
        "source": "planner",
        "planner_action_idx": int(action_idx),
    }]


def save_rendered_view_images(
    *,
    save_dir: str,
    trajectory_id: str,
    step_idx: int,
    images_base64: List[str],
    image_metadata: List[Dict[str, Any]],
    save_every: int = 1,
) -> List[str]:
    """Materialize rendered view PNGs and attach paths to their metadata."""

    if not save_dir or save_every <= 0 or step_idx % save_every != 0:
        return []
    case_dir = Path(save_dir) / safe_slug(trajectory_id, 48) / f"step_{int(step_idx):03d}"
    case_dir.mkdir(parents=True, exist_ok=True)

    paths: List[str] = []
    for image_idx, img_b64 in enumerate(images_base64, start=1):
        path = case_dir / f"view_{image_idx:02d}.png"
        image_bytes = base64.b64decode(img_b64.encode("utf-8"))
        with path.open("wb") as f:
            f.write(image_bytes)
        path_text = str(path)
        paths.append(path_text)
        if image_idx - 1 < len(image_metadata):
            image_metadata[image_idx - 1]["path"] = path_text
    if image_metadata:
        write_json(case_dir / "view_image_metadata.json", image_metadata)
    return paths


def extract_prompt_text(messages: List[Dict[str, Any]]) -> str:
    if not messages:
        return ""
    content = messages[0].get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return "\n\n".join(part for part in parts if part)
    return str(content)


def extract_image_payloads(messages: List[Dict[str, Any]]) -> List[str]:
    if not messages:
        return []
    content = messages[0].get("content", "")
    if not isinstance(content, list):
        return []

    images: List[str] = []
    prefix = "data:image/png;base64,"
    for item in content:
        if not isinstance(item, dict) or item.get("type") != "image_url":
            continue
        image_url = item.get("image_url", {})
        if not isinstance(image_url, dict):
            continue
        url = str(image_url.get("url", ""))
        if url.startswith(prefix):
            images.append(url[len(prefix):])
    return images


def _prediction_text(rec: Optional[Dict[str, Any]]) -> str:
    if not rec:
        return "(missing)"
    pred = rec.get("parsed_prediction")
    if isinstance(pred, dict):
        parts = [
            str(pred.get("action_type") or pred.get("action") or ""),
            str(pred.get("candidate") or pred.get("candidate_label") or pred.get("backend_node_id") or ""),
        ]
        value = pred.get("value")
        if value not in (None, ""):
            parts.append(str(value))
        text = " ".join(part for part in parts if part).strip()
        return text or str(pred)
    return str(pred or "(parse failed)")


def _metrics_text(rec: Optional[Dict[str, Any]]) -> str:
    if not rec:
        return "(missing)"
    metrics = rec.get("metrics", {})
    return (
        f"exact={bool(metrics.get('exact_match'))}, "
        f"type={bool(metrics.get('type_match'))}, "
        f"element={bool(metrics.get('element_match'))}, "
        f"parse_failed={bool(metrics.get('parse_failed'))}"
    )


def save_failure_cases(
    *,
    output_dir: str,
    mode: str,
    limit: int,
    case_records: List[Dict[str, Any]],
    trajectory_lookup: Dict[str, Dict[str, Any]],
    decision_lookup: Dict[Tuple[str, int], Dict[str, Any]],
) -> Dict[str, Any]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    saved = 0
    manifest: List[Dict[str, Any]] = []

    for idx, case in enumerate(case_records[: max(0, limit)]):
        tid = str(case.get("trajectory_id", ""))
        si = int(case.get("step_idx", -1))
        key = (tid, si)
        dp = decision_lookup.get(key, {})
        text_rec = case.get("text")
        view_rec = case.get("view")

        case_dir = root / f"{idx:03d}_{safe_slug(tid, 24)}_step{si:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)

        trajectory = trajectory_lookup.get(tid, {})
        if trajectory:
            write_json(case_dir / "trajectory.json", trajectory)

        decision_payload = {
            "trajectory_id": tid,
            "step_idx": si,
            "selection_mode": mode,
            "goal": dp.get("goal", ""),
            "reference": dp.get("reference"),
            "obs_raw": dp.get("obs_raw"),
            "candidates": dp.get("candidates", []),
            "current_step": dp.get("current_step"),
            "steps_prefix": dp.get("steps_prefix", []),
            "distill_record": dp.get("distill_record"),
            "conditions": {},
        }

        for name, rec in (("text", text_rec), ("view", view_rec)):
            if not rec:
                continue
            metrics = dict(rec.get("metrics", {}))
            decision_payload["conditions"][name] = {
                "metrics": metrics,
                "parsed_prediction": rec.get("parsed_prediction"),
                "n_views": rec.get("n_views", 0),
                "teacher_actions": rec.get("teacher_actions", []),
                "view_actions": rec.get("view_actions", []),
                "view_source": rec.get("view_source", ""),
                "view_image_paths": rec.get("view_image_paths", []),
                "view_image_metadata": rec.get("view_image_metadata", []),
                "recent_trace_steps": rec.get("recent_trace_steps", 0),
            }
            write_text(case_dir / f"{name}_prompt.txt", rec.get("prompt_text", ""))
            write_text(case_dir / f"{name}_response.txt", rec.get("response_text", ""))
            write_json(
                case_dir / f"{name}_result.json",
                {
                    "condition": name,
                    "metrics": metrics,
                    "parsed_prediction": rec.get("parsed_prediction"),
                    "reference": dp.get("reference"),
                    "teacher_actions": rec.get("teacher_actions", []),
                    "view_actions": rec.get("view_actions", []),
                    "view_source": rec.get("view_source", ""),
                    "view_image_paths": rec.get("view_image_paths", []),
                    "n_views": rec.get("n_views", 0),
                    "view_image_metadata": rec.get("view_image_metadata", []),
                    "recent_trace_steps": rec.get("recent_trace_steps", 0),
                },
            )

        if view_rec:
            write_json(case_dir / "view_image_metadata.json", view_rec.get("view_image_metadata", []))
            for image_idx, img_b64 in enumerate(view_rec.get("view_images_base64", []), start=1):
                image_bytes = base64.b64decode(img_b64.encode("utf-8"))
                with (case_dir / f"view_{image_idx:02d}.png").open("wb") as f:
                    f.write(image_bytes)

        summary_lines = [
            f"case_dir: {case_dir.name}",
            f"trajectory_id: {tid}",
            f"step_idx: {si}",
            f"selection_mode: {mode}",
            f"goal: {dp.get('goal', '')}",
            f"reference: {dp.get('reference')}",
            "",
            f"text_prediction: {_prediction_text(text_rec)}",
            f"text_metrics: {_metrics_text(text_rec)}",
            f"view_prediction: {_prediction_text(view_rec)}",
            f"view_metrics: {_metrics_text(view_rec)}",
            f"view_count: {len(view_rec.get('view_images_base64', [])) if view_rec else 0}",
            f"recent_trace_steps: {view_rec.get('recent_trace_steps', 0) if view_rec else 0}",
        ]
        if view_rec and view_rec.get("view_image_metadata"):
            summary_lines.append("")
            summary_lines.append("view_image_metadata:")
            for image_idx, meta in enumerate(view_rec.get("view_image_metadata", []), start=1):
                summary_lines.append(f"  view_{image_idx:02d}: {json.dumps(make_json_safe(meta), ensure_ascii=False)}")
        write_text(case_dir / "summary.txt", "\n".join(summary_lines) + "\n")

        write_json(case_dir / "decision_point.json", decision_payload)
        manifest.append(
            {
                "case_dir": str(case_dir),
                "trajectory_id": tid,
                "step_idx": si,
                "reference": dp.get("reference"),
                "text_prediction": _prediction_text(text_rec),
                "text_exact": bool(text_rec and text_rec.get("metrics", {}).get("exact_match")),
                "view_prediction": _prediction_text(view_rec),
                "view_exact": bool(view_rec and view_rec.get("metrics", {}).get("exact_match")),
                "has_text": bool(text_rec),
                "has_view": bool(view_rec),
                "view_images": len(view_rec.get("view_images_base64", [])) if view_rec else 0,
                "view_image_paths": view_rec.get("view_image_paths", []) if view_rec else [],
                "view_image_metadata": view_rec.get("view_image_metadata", []) if view_rec else [],
                "recent_trace_steps": view_rec.get("recent_trace_steps", 0) if view_rec else 0,
            }
        )
        saved += 1

    write_json(
        root / "manifest.json",
        {
            "mode": mode,
            "saved_cases": saved,
            "limit": limit,
            "cases": manifest,
        },
    )
    return {
        "dir": str(root),
        "mode": mode,
        "saved_cases": saved,
        "limit": limit,
    }


# ---------------------------------------------------------------------------
# Model inference (vLLM)
# ---------------------------------------------------------------------------

class VLMModelClient:
    """OpenAI-compatible VLM client."""

    def __init__(self, api_base: str, model_name: str, timeout: int = 120):
        self.api_base = api_base.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout
        self._url = f"{self.api_base}/chat/completions"
        self._models_url = f"{self.api_base}/models"

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 256,
        stop: List[str] | None = None,
    ) -> Dict[str, Any]:
        payload_dict = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop:
            payload_dict["stop"] = stop
        payload = json.dumps(payload_dict).encode("utf-8")

        req = urllib.request.Request(
            self._url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            print(f"  API error {e.code}: {body[:500]}", file=sys.stderr)
            try:
                parsed = json.loads(body)
            except Exception:
                parsed = None

            if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                return {
                    "error": dict(parsed["error"]),
                    "_http_status": e.code,
                }

            return {
                "error": {
                    "message": body[:2000] or f"HTTP {e.code}",
                    "type": "HTTPError",
                    "code": e.code,
                },
                "_http_status": e.code,
            }
        except Exception as e:
            print(f"  Request failed: {e}", file=sys.stderr)
            return {
                "error": {
                    "message": str(e),
                    "type": type(e).__name__,
                    "code": None,
                }
            }

    def list_models(self) -> List[str]:
        req = urllib.request.Request(
            self._models_url,
            headers={"Content-Type": "application/json"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"  Failed to query models from {self._models_url}: {e}", file=sys.stderr)
            return []

        models = []
        for item in data.get("data", []):
            model_id = item.get("id")
            if model_id:
                models.append(model_id)
        return models

    def text_only_chat(self, text: str, temperature: float = 0.0) -> str:
        messages = [{"role": "user", "content": text}]
        result = self.chat(messages, temperature=temperature)
        choices = result.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "")
        return ""

    def multimodal_chat(
        self,
        text: str,
        images_base64: List[str],
        temperature: float = 0.0,
    ) -> str:
        content = [{"type": "text", "text": text}]
        for img_b64 in images_base64:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            })
        messages = [{"role": "user", "content": content}]
        result = self.chat(messages, temperature=temperature)
        choices = result.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "")
        return ""


# ---------------------------------------------------------------------------
# Prediction parsing
# ---------------------------------------------------------------------------

def parse_prediction(text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON action prediction from model output."""
    text = text.strip()

    json_match = re.search(r'\{[^{}]*"action_type"\s*:\s*"[^"]*"[^{}]*\}', text)
    if not json_match:
        json_match = re.search(r'\{[^{}]*\}', text)

    if json_match:
        try:
            return json.loads(json_match.group(0))
        except Exception:
            pass

    return None


def evaluate_prediction(
    pred: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    reference: Dict[str, Any],
) -> Dict[str, bool]:
    """Compare prediction against reference action."""
    if isinstance(reference, str):
        try:
            reference = json.loads(reference)
        except Exception:
            reference = {}

    ref_type = (reference.get("action_type") or "").lower()
    ref_target = reference.get("target", "")
    ref_value = reference.get("value")

    pred_type = (pred.get("action_type") or "").lower()
    pred_candidate_label = (pred.get("candidate") or "").upper()
    pred_value = pred.get("value")

    # Map candidate label to backend_node_id
    pred_node_id = None
    candidate_idx = ord(pred_candidate_label) - ord("A") if len(pred_candidate_label) == 1 and "A" <= pred_candidate_label <= "Z" else -1
    if 0 <= candidate_idx < len(candidates):
        pred_node_id = str(candidates[candidate_idx].get("backend_node_id", ""))

    ref_node_id = extract_backend_node_id(ref_target)

    return {
        "exact_match": pred_type == ref_type and pred_node_id == ref_node_id,
        "type_match": pred_type == ref_type,
        "element_match": pred_node_id == ref_node_id and pred_node_id is not None,
        "value_match": (pred_value == ref_value) if ref_value is not None else (pred_value is None),
        "pred_type": pred_type,
        "ref_type": ref_type,
        "pred_node_id": pred_node_id,
        "ref_node_id": ref_node_id,
    }


# ---------------------------------------------------------------------------
# Main eval loop
# ---------------------------------------------------------------------------

def load_trajectory_data(path: str) -> List[Dict[str, Any]]:
    trajectories = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                trajectories.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return trajectories


def load_distill_data(path: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Build lookup: (trajectory_id, step_idx) -> distill record."""
    lookup = {}
    if not os.path.exists(path):
        return lookup

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                tid = rec.get("trajectory_id", "")
                sidx = rec.get("step_idx", -1)
                lookup[(tid, sidx)] = rec
            except json.JSONDecodeError:
                pass
    return lookup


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


def build_planner_view_predictor(
    planner_checkpoint: str,
    *,
    device_name: str = "auto",
    window_summary_channel: str = "action_frequency",
) -> Callable[[Dict[str, Any]], Tuple[Dict[str, Any], int]]:
    """Load a D1 planner checkpoint and return a per-decision view selector."""

    import torch

    from agent_system.view_compiler.view_types import get_action_by_index, view_action_to_dict
    from agent_system.view_planner.encoder import (
        GLOBAL_STATS_KEYS,
        EventWindowSummarizer,
        MiniLMTextEncoder,
        extract_global_stats,
    )
    from scripts.train_memcompiler_view_planner import ViewPolicyModel, load_torch

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    checkpoint = load_torch(Path(planner_checkpoint))
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Unsupported checkpoint format: {planner_checkpoint}")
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

    text_encoder = MiniLMTextEncoder()
    summarizer = EventWindowSummarizer(channel=window_summary_channel)

    def _predict(decision_point: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        stream = decision_point.get("_planner_event_stream")
        if stream is None:
            raise ValueError("planner decision point is missing _planner_event_stream")
        goal = str(decision_point.get("goal") or "")
        current_step = decision_point.get("current_step") or {}
        observation = current_step.get("o_t") or decision_point.get("current_obs_raw") or ""
        if not isinstance(observation, str):
            observation = json.dumps(observation, ensure_ascii=False)

        stats = extract_global_stats(stream)
        global_stats = torch.tensor(
            [float(stats.get(key, 0.0)) for key in GLOBAL_STATS_KEYS],
            dtype=torch.float32,
        )
        features = {
            "obs_embed": text_encoder.encode(observation).unsqueeze(0),
            "goal_embed": text_encoder.encode(goal).unsqueeze(0),
            "window_summary": summarizer.summarize(stream, env_idx=0).unsqueeze(0),
            "global_stats": global_stats.unsqueeze(0),
        }
        batch = {key: value.to(device) for key, value in features.items()}
        with torch.no_grad():
            logits = model(batch)
            action_idx = int(logits.argmax(dim=-1).item())
        return view_action_to_dict(get_action_by_index(action_idx)), action_idx

    return _predict


def validate_model_id(client: VLMModelClient, role: str) -> None:
    """Fail fast when the configured OpenAI-compatible model id is wrong."""
    available = client.list_models()
    if not available:
        print(f"[WARN] Could not verify {role} model id against {client.api_base}/models")
        return
    if client.model_name in available:
        return

    if len(available) == 1:
        resolved = available[0]
        print(
            f"[WARN] {role} model id '{client.model_name}' not found; "
            f"using the only available id '{resolved}' instead."
        )
        client.model_name = resolved
        return

    print(f"[ERROR] {role} model id not found: {client.model_name}", file=sys.stderr)
    print(f"[ERROR] Available model ids from {client.api_base}:", file=sys.stderr)
    for model_id in available:
        print(f"  - {model_id}", file=sys.stderr)
    raise SystemExit(1)


def run_evaluation(
    trajectory_path: str,
    distill_path: str,
    client: VLMModelClient,
    phi_annotator: Optional[Any] = None,
    limit: int = 0,
    start: int = 0,
    view_mode: str = "both",
    view_source: str = "teacher",
    top_k_views: int = 3,
    view_history_mode: str = "replace",
    recent_trace_steps: int = 2,
    planner_predictor: Optional[Callable[[Dict[str, Any]], Tuple[Mapping[str, Any], int]]] = None,
    save_view_dir: str = "",
    save_view_every: int = 1,
    save_failures_dir: str = "",
    save_failures_mode: str = "none",
    save_failures_limit: int = 50,
    api_concurrency: int = 64,
) -> Dict[str, Any]:
    recent_trace_steps = max(0, int(recent_trace_steps))
    trajectories = load_trajectory_data(trajectory_path)
    distill_lookup = load_distill_data(distill_path)
    trajectory_lookup = {
        str((traj.get("trajectory_id") or traj.get("id") or "")): traj
        for traj in trajectories
    }

    print(f"Loaded {len(trajectories)} trajectories, {len(distill_lookup)} distill records")

    if start > 0:
        trajectories = trajectories[start:]
    if limit > 0:
        trajectories = trajectories[:limit]

    print(f"Evaluating {len(trajectories)} trajectories")

    # Flatten to decision points
    decision_points = []
    decision_lookup: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for traj in trajectories:
        tid = traj.get("trajectory_id", "")
        goal = traj.get("goal") or traj.get("task_goal") or traj.get("instruction", "")
        steps = traj.get("steps") or []

        for si, step in enumerate(steps):
            # At least one step of history to have an event stream
            obs = parse_observation(step.get("o_t"))
            candidates = build_candidate_options(obs)
            reference = step.get("reference_next_action") or step.get("a_t")
            if not candidates or not reference:
                continue

            decision_points.append({
                "trajectory_id": tid,
                "step_idx": si,
                "goal": goal,
                "obs_raw": obs,
                "candidates": candidates,
                "reference": reference,
                "steps_prefix": steps[:si + 1],
                "current_step": step,
                "distill_record": distill_lookup.get((tid, si)),
            })
            decision_lookup[(tid, si)] = decision_points[-1]

    print(f"Total decision points: {len(decision_points)}")

    # Per-condition accumulators
    results_text: List[Dict[str, Any]] = []
    results_view: List[Dict[str, Any]] = []

    # ---- Phase 1: Pre-process all prompts and view images (CPU, fast) ----
    tasks: List[Dict[str, Any]] = []  # (idx, condition, messages, dp_info)

    compiler = None

    from agent_system.view_compiler.compiler import OpticCompiler
    compiler = OpticCompiler()
    stream_cache: Dict[str, Dict[str, Any]] = {}
    view_diagnostics: Counter = Counter()

    print("  Pre-processing prompts and rendering views ...")
    for idx, dp in enumerate(decision_points):
        tid = dp["trajectory_id"]
        si = dp["step_idx"]
        goal = dp["goal"]
        obs = dp["obs_raw"]
        candidates = dp["candidates"]
        reference = dp["reference"]
        current_obs_raw = dp.get("current_step", {}).get("o_t", "")

        # Condition A: Text only
        if view_mode in ("text", "both"):
            text_prompt = build_text_prompt(
                goal,
                obs,
                dp["steps_prefix"][:-1],
                si,
                candidates,
                include_history=True,
                current_obs_raw=current_obs_raw,
            )
            tasks.append({
                "idx": idx,
                "condition": "text",
                "messages": [{"role": "user", "content": text_prompt}],
                "prompt_text": text_prompt,
                "tid": tid,
                "si": si,
                "candidates": candidates,
                "reference": reference,
            })

        # Condition B: View replaces text history
        if view_mode in ("view", "both"):
            distill_rec = distill_lookup.get((tid, si), {})
            view_images_base64 = []
            view_image_metadata = []
            teacher_actions = distill_rec.get("teacher_top_actions") or []
            rendered_image_paths: List[str] = []
            recent_trace_records = build_recent_trace_records(
                dp["steps_prefix"][:-1],
                current_step=si,
                step_count=recent_trace_steps,
                observation_keys=("o_t", "observation"),
                action_keys=("a_t", "reference_next_action"),
                result_keys=("y_t", "result"),
                field_labels=("o_t", "a_t", "y_t"),
                observation_limit=4096,
                action_limit=4096,
                result_limit=4096,
            )
            if recent_trace_records:
                view_diagnostics["recent_trace_available"] += 1

            stream = None

            def ensure_stream():
                nonlocal stream
                if stream is not None:
                    return stream
                cache_entry = stream_cache.get(tid)
                if cache_entry is None or cache_entry.get("next_step_idx", 0) > si:
                    from agent_system.event_stream.event_stream import EventStream
                    cache_entry = {
                        "stream": EventStream(batch_size=1),
                        "next_step_idx": 0,
                    }
                    stream_cache[tid] = cache_entry

                stream = cache_entry["stream"]
                next_step_idx = int(cache_entry.get("next_step_idx", 0))
                steps_before_current = dp["steps_prefix"][:-1]
                while next_step_idx < si and next_step_idx < len(steps_before_current):
                    _append_step_to_stream(
                        stream,
                        steps_before_current[next_step_idx],
                        next_step_idx,
                        annotator=phi_annotator,
                    )
                    next_step_idx += 1
                cache_entry["next_step_idx"] = next_step_idx
                stream = cache_entry["stream"]
                return stream

            if view_source == "planner":
                dp["_planner_event_stream"] = ensure_stream()
            view_actions = select_view_actions_for_decision(
                view_source=view_source,
                distill_record=distill_rec,
                decision_point=dp,
                planner_predictor=planner_predictor,
            )

            if view_actions:
                stream = ensure_stream()
                for va_entry in view_actions[:top_k_views]:
                    image, data = render_view_image_with_data(
                        stream, va_entry,
                        goal=goal,
                        obs_text=dp["steps_prefix"][si].get("o_t", ""),
                        compiler=compiler,
                    )
                    entries = getattr(data, "entries", None) if data is not None else None
                    if data is not None:
                        view_diagnostics[f"view_type:{getattr(data, 'view_type', 'unknown')}"] += 1
                    if image and entries:
                        view_type = getattr(data, "view_type", "unknown") if data is not None else "unknown"
                        original_size = image.size
                        original_info = dict(image.info)
                        trace_size = None
                        if recent_trace_records:
                            trace_img = render_recent_trace_image(recent_trace_records, width=image.width)
                            if trace_img is not None:
                                trace_size = trace_img.size
                            image = stack_recent_trace_on_view(trace_img, image)
                            view_diagnostics["recent_trace_attached"] += 1
                        meta = collect_image_metadata(
                            image,
                            source=f"{view_source}_view",
                            view_type=view_type,
                            original_size=original_size,
                            trace_size=trace_size,
                        )
                        for key in ("state_table_band_count", "state_table_max_width", "state_table_steps_per_band"):
                            if key in original_info and key not in meta:
                                meta[key] = original_info[key]
                        meta["recent_trace_steps"] = recent_trace_steps
                        if va_entry.get("source") == "planner":
                            meta["planner_action_idx"] = va_entry.get("planner_action_idx")
                        meta["view_action"] = va_entry.get("a_view", va_entry)
                        view_image_metadata.append(meta)
                        view_diagnostics[f"image_final_width_bucket:{(image.width // 200) * 200}"] += 1
                        if image.width > 1024:
                            view_diagnostics["image_width_gt_1024"] += 1
                        view_images_base64.append(encode_image_base64(image))
                    elif image:
                        view_diagnostics["skipped_empty_view"] += 1
                    else:
                        view_diagnostics["render_failed"] += 1

            if not view_images_base64 and recent_trace_records:
                trace_img = render_recent_trace_image(recent_trace_records)
                if trace_img is not None:
                    view_image_metadata.append(
                        collect_image_metadata(
                            trace_img,
                            source="recent_trace_only",
                            view_type="recent_trace",
                        )
                    )
                    view_image_metadata[-1]["recent_trace_steps"] = recent_trace_steps
                    view_images_base64.append(encode_image_base64(trace_img))
                    view_diagnostics["recent_trace_only"] += 1

            if view_images_base64 and save_view_dir:
                rendered_image_paths = save_rendered_view_images(
                    save_dir=save_view_dir,
                    trajectory_id=tid,
                    step_idx=si,
                    images_base64=view_images_base64,
                    image_metadata=view_image_metadata,
                    save_every=save_view_every,
                )

            include_text_history_for_view = view_history_mode == "augment"
            view_prompt = build_text_prompt(
                goal, obs, dp["steps_prefix"][:-1], si, candidates,
                include_history=include_text_history_for_view,
                current_obs_raw=current_obs_raw,
            )
            if view_images_base64:
                if view_history_mode == "augment":
                    view_prompt += (
                        "\n\nAdditional optical view image(s) are attached. "
                        "Use them as a compact visual summary of prior interactions; "
                        "the current candidate letters are defined only in the text above."
                    )
                else:
                    recent_note = (
                        f" Each image begins with a RecentTrace panel containing the last {recent_trace_steps} full text-history step(s), "
                        f"followed by the {view_source}-selected compressed optical view."
                        if recent_trace_steps > 0
                        else f" The image(s) contain the {view_source}-selected compressed optical view."
                    )
                    view_prompt += (
                        "\n\nOptical view image(s) are attached as the interaction history."
                        f"{recent_note} "
                        "Read the image values before choosing from the current candidate letters."
                    )
            else:
                view_prompt += (
                    "\n\nNo optical view image was rendered for this sample. "
                    "Do not use hidden text history; choose from the current page context and candidates only."
                )

            if view_images_base64:
                content = [{"type": "text", "text": view_prompt}]
                for img_b64 in view_images_base64:
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}})
                view_messages = [{"role": "user", "content": content}]
            else:
                view_messages = [{"role": "user", "content": view_prompt}]

            tasks.append({
                "idx": idx,
                "condition": "view",
                "messages": view_messages,
                "prompt_text": view_prompt,
                "tid": tid,
                "si": si,
                "candidates": candidates,
                "reference": reference,
                "n_views": len(view_images_base64),
                "view_images_base64": list(view_images_base64),
                "view_image_metadata": list(view_image_metadata),
                "teacher_actions": teacher_actions[:top_k_views],
                "view_actions": view_actions[:top_k_views],
                "view_source": view_source,
                "view_image_paths": list(rendered_image_paths),
                "recent_trace_steps": recent_trace_steps,
            })
            view_diagnostics[f"n_views:{len(view_images_base64)}"] += 1

        if (idx + 1) % 20 == 0:
            msg = f"  pre-process progress: {idx + 1}/{len(decision_points)}"
            if phi_annotator is not None and hasattr(phi_annotator, "stats"):
                phi_total = phi_annotator.stats.get("total", 0)
                msg += f" | phi_calls={phi_total}"
            print(msg)

    print(f"  Prepared {len(tasks)} API tasks, dispatching with concurrency={api_concurrency} ...")

    # ---- Phase 2: Concurrent API calls ----
    def _api_call(task: Dict[str, Any]) -> Dict[str, Any]:
        result = client.chat(task["messages"], temperature=0.0, max_tokens=256)
        choices = result.get("choices", [])
        response_text = ""
        if choices:
            response_text = choices[0].get("message", {}).get("content", "")
        task["response_text"] = response_text
        return task

    completed = 0
    with ThreadPoolExecutor(max_workers=api_concurrency) as executor:
        futures = {executor.submit(_api_call, t): t for t in tasks}
        for future in as_completed(futures):
            task = future.result()
            completed += 1
            if completed % 100 == 0:
                print(f"  progress: {completed}/{len(tasks)} API calls")

    print(f"  All {len(tasks)} API calls completed, parsing results ...")

    # ---- Phase 3: Parse results and compute metrics ----
    task_result_records: List[Dict[str, Any]] = []
    for task in tasks:
        response_text = task["response_text"]
        condition = task["condition"]
        candidates = task["candidates"]
        reference = task["reference"]
        tid = task["tid"]
        si = task["si"]

        pred = parse_prediction(response_text)
        if pred:
            eval_result = evaluate_prediction(pred, candidates, reference)
            eval_result["response_raw"] = response_text[:200]
            eval_result["trajectory_id"] = tid
            eval_result["step_idx"] = si
            task_result_records.append({
                "trajectory_id": tid,
                "step_idx": si,
                "condition": condition,
                "metrics": dict(eval_result),
                "parsed_prediction": pred,
                "response_text": response_text,
                "prompt_text": task.get("prompt_text", extract_prompt_text(task.get("messages", []))),
                "n_views": task.get("n_views", 0),
                "view_images_base64": list(task.get("view_images_base64", [])),
                "view_image_metadata": list(task.get("view_image_metadata", [])),
                "teacher_actions": task.get("teacher_actions", []),
                "view_actions": task.get("view_actions", []),
                "view_source": task.get("view_source", ""),
                "view_image_paths": task.get("view_image_paths", []),
                "recent_trace_steps": task.get("recent_trace_steps", 0),
            })
            if condition == "view":
                eval_result["n_views"] = task.get("n_views", 0)
                results_view.append(eval_result)
            else:
                results_text.append(eval_result)
        else:
            fail_entry = {
                "trajectory_id": tid,
                "step_idx": si,
                "exact_match": False,
                "type_match": False,
                "element_match": False,
                "value_match": False,
                "parse_failed": True,
                "response_raw": response_text[:200],
            }
            task_result_records.append({
                "trajectory_id": tid,
                "step_idx": si,
                "condition": condition,
                "metrics": dict(fail_entry),
                "parsed_prediction": None,
                "response_text": response_text,
                "prompt_text": task.get("prompt_text", extract_prompt_text(task.get("messages", []))),
                "n_views": task.get("n_views", 0),
                "view_images_base64": list(task.get("view_images_base64", [])),
                "view_image_metadata": list(task.get("view_image_metadata", [])),
                "teacher_actions": task.get("teacher_actions", []),
                "view_actions": task.get("view_actions", []),
                "view_source": task.get("view_source", ""),
                "view_image_paths": task.get("view_image_paths", []),
                "recent_trace_steps": task.get("recent_trace_steps", 0),
            })
            if condition == "view":
                fail_entry["n_views"] = task.get("n_views", 0)
                results_view.append(fail_entry)
            else:
                results_text.append(fail_entry)

    # ---- Aggregate ----
    def compute_stats(results: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
        total = len(results)
        if total == 0:
            return {"condition": label, "total": 0, "trajectory_sr": 0, "trajectory_sr_pct": 0.0, "total_trajectories": 0}

        exact = sum(1 for r in results if r.get("exact_match"))
        type_ok = sum(1 for r in results if r.get("type_match"))
        elem_ok = sum(1 for r in results if r.get("element_match"))
        parse_fail = sum(1 for r in results if r.get("parse_failed"))

        pred_types = Counter()
        trajectory_success: Dict[str, bool] = {}
        for r in results:
            pt = r.get("pred_type") or "?"
            pred_types[pt] += 1
            tid = r.get("trajectory_id")
            if not tid:
                continue
            step_success = bool(r.get("exact_match"))
            if tid not in trajectory_success:
                trajectory_success[tid] = step_success
            else:
                trajectory_success[tid] = trajectory_success[tid] and step_success

        total_trajectories = len(trajectory_success)
        trajectory_sr = sum(1 for ok in trajectory_success.values() if ok)
        trajectory_sr_pct = (trajectory_sr / total_trajectories * 100) if total_trajectories else 0.0

        return {
            "condition": label,
            "total": total,
            "exact_match": exact,
            "exact_match_pct": exact / total * 100,
            "type_match": type_ok,
            "type_match_pct": type_ok / total * 100,
            "element_match": elem_ok,
            "element_match_pct": elem_ok / total * 100,
            "parse_failed": parse_fail,
            "parse_failed_pct": parse_fail / total * 100,
            "pred_type_distribution": dict(pred_types.most_common()),
            "trajectory_sr": trajectory_sr,
            "trajectory_sr_pct": trajectory_sr_pct,
            "total_trajectories": total_trajectories,
        }

    stats_text = compute_stats(results_text, "text-only")
    stats_view = compute_stats(results_view, "text+view")

    failure_artifacts: Dict[str, Any] = {}
    if save_failures_dir and save_failures_mode != "none":
        grouped: Dict[Tuple[str, int], Dict[str, Dict[str, Any]]] = {}
        for rec in task_result_records:
            key = (str(rec.get("trajectory_id", "")), int(rec.get("step_idx", -1)))
            grouped.setdefault(key, {})[str(rec.get("condition", ""))] = rec

        selected_cases: List[Dict[str, Any]] = []
        for (tid, si), pair in grouped.items():
            text_rec = pair.get("text")
            view_rec = pair.get("view")
            text_ok = bool(text_rec and text_rec.get("metrics", {}).get("exact_match"))
            view_ok = bool(view_rec and view_rec.get("metrics", {}).get("exact_match"))

            keep = False
            if save_failures_mode == "view_regression":
                keep = bool(text_rec and view_rec and text_ok and not view_ok)
            elif save_failures_mode == "view_failed":
                keep = bool(view_rec and not view_ok)
            elif save_failures_mode == "any_failed":
                keep = any(
                    not bool(rec.get("metrics", {}).get("exact_match"))
                    for rec in pair.values()
                )

            if keep:
                selected_cases.append({
                    "trajectory_id": tid,
                    "step_idx": si,
                    "text": text_rec,
                    "view": view_rec,
                })

        selected_cases.sort(key=lambda item: (item["trajectory_id"], item["step_idx"]))
        failure_artifacts = save_failure_cases(
            output_dir=save_failures_dir,
            mode=save_failures_mode,
            limit=save_failures_limit,
            case_records=selected_cases,
            trajectory_lookup=trajectory_lookup,
            decision_lookup=decision_lookup,
        )

    return {
        "total_decision_points": len(decision_points),
        "evaluated_text": len(results_text),
        "evaluated_view": len(results_view),
        "text_only": stats_text,
        "text_plus_view": stats_view,
        "view_source": view_source,
        "top_k_views": top_k_views,
        "view_history_mode": view_history_mode,
        "recent_trace_steps": recent_trace_steps,
        "save_view_dir": save_view_dir,
        "view_diagnostics": dict(view_diagnostics.most_common()),
        "model": client.model_name,
        "api_base": client.api_base,
        "phi_backend": "qwen" if phi_annotator is not None else "none",
        "phi_stats": phi_annotator.stats if phi_annotator is not None and hasattr(phi_annotator, "stats") else {},
        "failure_artifacts": failure_artifacts,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compare text-only vs text+optical-view for Mind2Web action prediction",
    )
    parser.add_argument("--trajectory-path", default="data/memcompiler/reference_policy_mind2web_325.jsonl")
    parser.add_argument("--distill-path", default="logs/memcompiler/mind2web_distill_325.jsonl")
    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--model-name", default="Qwen3-VL-8B-Instruct")
    parser.add_argument("--phi-backend", choices=["none", "qwen", "api", "vllm"], default="qwen")
    parser.add_argument("--qwen-model-path", default="/home/Administrator/models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--phi-api-base", default="")
    parser.add_argument("--phi-model-name", default="")
    parser.add_argument("--phi-max-new-tokens", type=int, default=256)
    parser.add_argument("--phi-timeout", type=int, default=300)
    parser.add_argument("--limit", type=int, default=0, help="max trajectories to evaluate (0=all)")
    parser.add_argument("--start", type=int, default=0, help="start offset in trajectories")
    parser.add_argument("--view-mode", choices=["text", "view", "both"], default="both")
    parser.add_argument(
        "--view-source",
        choices=["teacher", "planner"],
        default="teacher",
        help="teacher uses Step-B teacher_top_actions; planner uses --planner-checkpoint to select views online.",
    )
    parser.add_argument("--planner-checkpoint", default="", help="D1/final planner checkpoint for --view-source planner.")
    parser.add_argument("--planner-device", default="auto", help="Device for planner checkpoint inference: auto/cuda/cpu.")
    parser.add_argument(
        "--window-summary-channel",
        choices=["legacy", "action_frequency"],
        default="action_frequency",
        help="Encoder window-summary channel used by the planner checkpoint.",
    )
    parser.add_argument("--top-k-views", type=int, default=3, help="number of teacher view images to include")
    parser.add_argument(
        "--recent-trace-steps",
        type=int,
        default=2,
        help="Number of most recent raw history steps to render at the top of each optical view (0 disables).",
    )
    parser.add_argument(
        "--disable-recent-trace",
        action="store_true",
        help="Disable the RecentTrace panel regardless of --recent-trace-steps.",
    )
    parser.add_argument(
        "--view-history-mode",
        choices=["augment", "replace"],
        default="replace",
        help="replace uses only view images for history; augment keeps text history and adds view images",
    )
    parser.add_argument(
        "--save-failures-dir",
        default="",
        help="Optional directory to save failed decision points with prompts, responses, trajectory JSON, and rendered view PNGs.",
    )
    parser.add_argument(
        "--save-failures-mode",
        choices=["none", "view_failed", "view_regression", "any_failed"],
        default="none",
        help="Which failed cases to save. view_regression means text exact but view not exact.",
    )
    parser.add_argument(
        "--save-failures-limit",
        type=int,
        default=50,
        help="Maximum number of failure cases to materialize when --save-failures-dir is set.",
    )
    parser.add_argument("--save-view-dir", default="", help="Optional directory to save every rendered view PNG.")
    parser.add_argument("--save-view-every", type=int, default=1, help="Save every Nth step when --save-view-dir is set.")
    parser.add_argument("--api-concurrency", type=int, default=64, help="max concurrent API requests")
    parser.add_argument("--output", default="results/mind2web_text_vs_view.json")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    if not os.path.exists(args.trajectory_path):
        print(f"Trajectory file not found: {args.trajectory_path}")
        sys.exit(1)

    if args.phi_backend in {"api", "vllm"}:
        if not args.phi_api_base:
            args.phi_api_base = args.api_base
        if not args.phi_model_name:
            args.phi_model_name = args.qwen_model_path
    if args.disable_recent_trace:
        args.recent_trace_steps = 0
    args.recent_trace_steps = max(0, int(args.recent_trace_steps))
    if args.view_source == "planner" and not args.planner_checkpoint:
        print("--view-source planner requires --planner-checkpoint", file=sys.stderr)
        sys.exit(1)
    if args.save_failures_mode != "none" and not args.save_failures_dir:
        output_path = Path(args.output)
        stem = output_path.stem or "mind2web_text_vs_view"
        args.save_failures_dir = str(output_path.with_name(f"{stem}_failures"))

    client = VLMModelClient(
        api_base=args.api_base,
        model_name=args.model_name,
        timeout=args.timeout,
    )
    validate_model_id(client, "main")
    args.model_name = client.model_name

    if args.phi_backend in {"api", "vllm"}:
        phi_client = VLMModelClient(
            api_base=args.phi_api_base,
            model_name=args.phi_model_name,
            timeout=args.phi_timeout,
        )
        validate_model_id(phi_client, "phi")
        args.phi_model_name = phi_client.model_name

    phi_annotator, phi_enabled = _build_phi_annotator(args)
    planner_predictor = None
    if args.view_source == "planner":
        planner_predictor = build_planner_view_predictor(
            args.planner_checkpoint,
            device_name=args.planner_device,
            window_summary_channel=args.window_summary_channel,
        )

    print(f"API base: {args.api_base}")
    print(f"Model: {args.model_name}")
    print(f"Phi backend: {args.phi_backend}")
    if args.phi_backend == "qwen":
        print(f"Phi model: {args.qwen_model_path}")
    if args.phi_backend in {"api", "vllm"}:
        print(f"Phi API base: {args.phi_api_base}")
        print(f"Phi model: {args.phi_model_name}")
    print(f"View mode: {args.view_mode}")
    print(f"View source: {args.view_source}")
    if args.view_source == "planner":
        print(f"Planner checkpoint: {args.planner_checkpoint}")
        print(f"Window summary channel: {args.window_summary_channel}")
    print(f"View history mode: {args.view_history_mode}")
    print(f"Top-K views: {args.top_k_views}")
    print(f"RecentTrace steps: {args.recent_trace_steps}")
    if args.save_view_dir:
        print(f"Saving rendered views to: {args.save_view_dir} (every {args.save_view_every} step)")
    if args.save_failures_dir and args.save_failures_mode != "none":
        print(f"Failure save dir: {args.save_failures_dir}")
        print(f"Failure save mode: {args.save_failures_mode} (limit={args.save_failures_limit})")
    print()

    t0 = time.time()
    report = run_evaluation(
        trajectory_path=args.trajectory_path,
        distill_path=args.distill_path,
        client=client,
        phi_annotator=phi_annotator if phi_enabled else None,
        limit=args.limit,
        start=args.start,
        view_mode=args.view_mode,
        view_source=args.view_source,
        top_k_views=args.top_k_views,
        view_history_mode=args.view_history_mode,
        recent_trace_steps=args.recent_trace_steps,
        planner_predictor=planner_predictor,
        save_view_dir=args.save_view_dir,
        save_view_every=args.save_view_every,
        save_failures_dir=args.save_failures_dir,
        save_failures_mode=args.save_failures_mode,
        save_failures_limit=args.save_failures_limit,
        api_concurrency=args.api_concurrency,
    )
    elapsed = time.time() - t0
    report["elapsed_sec"] = elapsed
    report["phi_backend"] = args.phi_backend
    report["view_source"] = args.view_source
    report["planner_checkpoint"] = args.planner_checkpoint
    report["window_summary_channel"] = args.window_summary_channel
    report["save_view_dir"] = args.save_view_dir
    if args.phi_backend == "qwen":
        report["phi_model"] = args.qwen_model_path
    elif args.phi_backend in {"api", "vllm"}:
        report["phi_api_base"] = args.phi_api_base
        report["phi_model"] = args.phi_model_name

    # ---- Print report ----
    print()
    print("=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    for stats in [report["text_only"], report["text_plus_view"]]:
        if stats.get("total", 0) == 0:
            print(f"\n[{stats['condition']}] No results")
            continue
        print(f"\n--- {stats['condition']} ---")
        print(f"  Total:           {stats['total']}")
        print(f"  Exact match:     {stats['exact_match']}/{stats['total']} ({stats['exact_match_pct']:.1f}%)")
        print(f"  Type match:      {stats['type_match']}/{stats['total']} ({stats['type_match_pct']:.1f}%)")
        print(f"  Element match:   {stats['element_match']}/{stats['total']} ({stats['element_match_pct']:.1f}%)")
        print(f"  Parse failed:    {stats['parse_failed']}/{stats['total']} ({stats['parse_failed_pct']:.1f}%)")
        print(f"  SR:              {stats.get('trajectory_sr', 0)}/{stats.get('total_trajectories', 0)} ({stats.get('trajectory_sr_pct', 0.0):.1f}%)")
        print(f"  Pred types:      {stats.get('pred_type_distribution', {})}")

    if report["text_only"].get("total", 0) > 0 and report["text_plus_view"].get("total", 0) > 0:
        delta = report["text_plus_view"]["exact_match_pct"] - report["text_only"]["exact_match_pct"]
        sign = "+" if delta >= 0 else ""
        print(f"\n=== Δ (view - text) exact match: {sign}{delta:.1f}% ===")

    if report.get("view_diagnostics"):
        print(f"\nView diagnostics: {report['view_diagnostics']}")
    if report.get("phi_stats"):
        print(f"Phi stats: {report['phi_stats']}")
    if report.get("failure_artifacts", {}).get("saved_cases", 0):
        print(f"Failure artifacts: {report['failure_artifacts']}")

    print(f"\nElapsed: {elapsed:.1f}s")

    # Save
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    write_json(Path(args.output), report)
    print(f"Report saved to: {args.output}")


if __name__ == "__main__":
    main()
