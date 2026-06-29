"""Evaluate a ReAct-style Qwen baseline on WebShop.

This script is intentionally independent from the RL trainer. It runs WebShop
episodes directly, prompts a local Hugging Face Qwen/Qwen-VL model, projects the
model output to an admissible action when possible, and reports success rate.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


DEFAULT_MODEL_PATH = "/home/Administrator/models/Qwen2.5-VL-7B-Instruct"
DEFAULT_DATA_ROOT = "/home/Administrator/.cache/webshop"
DEFAULT_OUTPUT_PATH = "results/webshop_react_qwen25vl7b_baseline.jsonl"
DEFAULT_TENSOR_PARALLEL_SIZE = 4
DEFAULT_MAX_PROMPT_LENGTH = 4096
DEFAULT_MAX_RESPONSE_LENGTH = 512
DEFAULT_TEMPERATURE = 0.4
DEFAULT_TOP_P = 1.0
DEFAULT_STATE_FORMAT = "text"
DEFAULT_HUMAN_GOALS = 0
DEFAULT_MAX_REPROMPTS = 2
DEFAULT_CLICK_ITEM_NAME = 0

_LEGACY_REQUEST_PROMPT_TEMPLATE = """You are an expert autonomous agent operating in the WebShop e-commerce environment.
Your task is to: {task_description}.

## Current Progress
Prior to this step, you have already taken {step_count} step(s).
Below are the most recent {history_length} observations and the corresponding actions you took:
{action_history}

You are now at step {current_step} and your current observation is:
{current_observation}

Your admissible actions of the current situation are:
[{available_actions}]

Now it’s your turn to take one action for the current step.
You should first reason step-by-step about the current situation, then choose the admissible action that best advances the shopping goal.

Your reasoning MUST be enclosed within <think> </think> tags.
Your action MUST be enclosed within <action> </action> tags."""

PROMPT_TEMPLATE_NO_HIS = """
You are an expert autonomous agent operating in the WebShop e-commerce environment. 
Your task is to: {task_description}.
Your current observation is: {current_observation}.
Your admissible actions of the current situation are: 
[
{available_actions}
].

Now it's your turn to take one action for the current step.
You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

PROMPT_TEMPLATE = """
You are an expert autonomous agent operating in the WebShop e-commerce environment.
Your task is to: {task_description}.
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}.
Your admissible actions of the current situation are: 
[
{available_actions}
].

Now it's your turn to take one action for the current step.
You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""


@dataclass
class EpisodeResult:
    idx: int
    goal: str
    score: float
    success: bool
    steps: int
    invalid_actions: int
    reprompts: int
    elapsed_sec: float


def build_action_history(history: Sequence[tuple[str, str]], history_length: int = 2) -> str:
    """Render history exactly like GiGPO SimpleMemory.fetch for one environment."""
    if not history or history_length <= 0:
        return ""

    lines: list[str] = []
    for observation, action in history[-history_length:]:
        clean_observation = observation.replace("\n", " ")
        clean_action = action.replace("\n", " ")
        lines.append(f"[Observation]: {clean_observation} [Action]: {clean_action}")
    return "\n".join(lines)


def format_react_prompt(
    *,
    task_description: str,
    step_count: int,
    action_history: str,
    current_step: int,
    current_observation: str,
    available_actions: Sequence[str],
    history_length: int = 2,
) -> str:
    """Fill the GiGPO WebShop ReAct prompt template."""
    available_actions_text = format_available_actions_for_prompt(available_actions)
    if step_count <= 0 or history_length <= 0:
        return PROMPT_TEMPLATE_NO_HIS.format(
            task_description=task_description,
            current_observation=current_observation,
            available_actions=available_actions_text,
        )

    return PROMPT_TEMPLATE.format(
        task_description=task_description,
        step_count=step_count,
        history_length=history_length,
        action_history=action_history,
        current_step=current_step,
        current_observation=current_observation,
        available_actions=available_actions_text,
    )


def format_available_actions_for_prompt(available_actions: Sequence[str]) -> str:
    """Render actions the same way the GiGPO WebShop env manager does."""
    return "\n".join(f"'{action}'," for action in available_actions)


def strip_outer_action_quotes(action: str) -> str:
    action = action.strip()
    if len(action) >= 2 and action[0] == action[-1] and action[0] in {"'", '"'}:
        return action[1:-1].strip()
    return action


def choose_admissible_action(
    response: str,
    available_actions: Sequence[str],
    *,
    normalize_action_quotes: bool = True,
) -> tuple[str, bool]:
    """Project model text with GiGPO's WebShop projection function."""
    del available_actions
    original = response
    lowered = response.lower()
    start_tag = "<action>"
    end_tag = "</action>"
    start_idx = lowered.find(start_tag)
    end_idx = lowered.find(end_tag)
    valid = start_idx != -1 and end_idx != -1
    if valid:
        action = lowered[start_idx + len(start_tag) : end_idx].strip().lower()
        if normalize_action_quotes:
            action = strip_outer_action_quotes(action)
    else:
        action = lowered[-20:]

    if original.find("<think>") == -1 or original.find("</think>") == -1:
        valid = False
    if re.search(r"[\u4e00-\u9fff]", original):
        valid = False

    return action, bool(valid)


def format_paper_webshop_actions(available_info: dict) -> list[str]:
    """Format WebShop actions like the training/appendix execution protocol."""
    unknown_keys = set(available_info) - {"has_search_bar", "clickables"}
    if unknown_keys:
        raise ValueError(f"Unknown WebShop available action keys: {sorted(unknown_keys)}")

    actions: list[str] = []
    if available_info.get("has_search_bar"):
        actions.append("search[<your query>]")
    for clickable in available_info.get("clickables", []):
        actions.append(f"click[{clickable}]")
    return actions


def extract_gigpo_task_from_observation(observation: str) -> str:
    """Extract the WebShop instruction the same way GiGPO's env manager does."""
    parts = observation.split(" [SEP] ")
    if len(parts) >= 3 and parts[1] == "Instruction:":
        return parts[2]
    raise ValueError(f"Cannot extract WebShop task from observation: {observation[:200]}")


def format_gigpo_observation(observation: str, task_description: str) -> str:
    """Remove repeated instruction text from WebShop observations like GiGPO."""
    parts = observation.split(" [SEP] ")
    try:
        task_index = parts.index(task_description)
    except ValueError:
        return observation
    return " [SEP] ".join(f"'{part}'" for part in parts[task_index + 1 :])


def build_reprompt_prompt(
    prompt: str,
    response: str,
    invalid_action: str,
    available_actions: Sequence[str],
) -> str:
    return (
        f"{prompt}\n\n"
        "Your previous response did not choose an admissible action.\n"
        "The extracted action is not an admissible action.\n"
        f"Previous response:\n{response}\n\n"
        f"Extracted invalid action:\n{invalid_action}\n\n"
        "Choose exactly one action from this admissible action list, with no changes in spelling, "
        "case, spaces, or brackets for click actions. If the list contains search[<your query>], "
        "replace <your query> with a concrete search query:\n"
        f"[{format_available_actions_for_prompt(available_actions)}]\n\n"
        "Return your corrected reasoning in <think> </think> tags and your corrected action in "
        "<action> </action> tags."
    )


def select_action_with_reprompt(
    policy,
    prompt: str,
    available_actions: Sequence[str],
    max_reprompts: int,
    normalize_action_quotes: bool = True,
) -> tuple[str, bool, str, int]:
    response = policy.generate(prompt)
    action, valid = choose_admissible_action(
        response,
        available_actions,
        normalize_action_quotes=normalize_action_quotes,
    )
    reprompts = 0
    while not valid and reprompts < max_reprompts:
        reprompts += 1
        reprompt = build_reprompt_prompt(prompt, response, action, available_actions)
        response = policy.generate(reprompt)
        action, valid = choose_admissible_action(
            response,
            available_actions,
            normalize_action_quotes=normalize_action_quotes,
        )
    return action, valid, response, reprompts


def build_trajectory_step_record(
    *,
    idx: int,
    goal: str,
    step: int,
    observation: str,
    available_actions: Sequence[str],
    action_history: str,
    prompt: str,
    response: str,
    action: str,
    valid: bool,
    reprompts: int,
    reward: float,
    score: float,
    done: bool,
    next_observation: str,
    next_available_actions: Sequence[str],
) -> dict:
    return {
        "idx": idx,
        "goal": goal,
        "step": step,
        "observation": observation,
        "available_actions": list(available_actions),
        "action_history": action_history,
        "prompt": prompt,
        "response": response,
        "action": action,
        "valid": valid,
        "reprompts": reprompts,
        "reward": float(reward),
        "score": float(score),
        "done": bool(done),
        "next_observation": next_observation,
        "next_available_actions": list(next_available_actions),
    }


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def truncate_tokens(tokenizer, text: str, max_tokens: int, keep_tail: bool = False) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    if max_tokens <= 0:
        return ""
    kept = ids[-max_tokens:] if keep_tail else ids[:max_tokens]
    suffix = "\n[truncated]" if not keep_tail else "[truncated]\n"
    rendered = tokenizer.decode(kept, skip_special_tokens=True)
    return f"{suffix}{rendered}" if keep_tail else f"{rendered}{suffix}"


def fit_prompt_to_budget(
    tokenizer,
    *,
    task_description: str,
    step_count: int,
    action_history: str,
    current_step: int,
    current_observation: str,
    available_actions: Sequence[str],
    history_length: int,
    max_prompt_length: int,
) -> str:
    """Keep the prompt under the requested token budget, preserving valid actions."""
    prompt = format_react_prompt(
        task_description=task_description,
        step_count=step_count,
        action_history=action_history,
        current_step=current_step,
        current_observation=current_observation,
        available_actions=available_actions,
        history_length=history_length,
    )
    if token_count(tokenizer, prompt) <= max_prompt_length:
        return prompt

    actions_tokens = token_count(tokenizer, format_available_actions_for_prompt(available_actions))
    template_tokens = max(token_count(tokenizer, PROMPT_TEMPLATE), token_count(tokenizer, PROMPT_TEMPLATE_NO_HIS))
    fixed_budget = template_tokens + token_count(tokenizer, task_description) + actions_tokens
    variable_budget = max(512, max_prompt_length - fixed_budget)
    history_budget = min(1024, max(128, variable_budget // 4))
    observation_budget = max(256, variable_budget - history_budget)

    return format_react_prompt(
        task_description=task_description,
        step_count=step_count,
        action_history=truncate_tokens(tokenizer, action_history, history_budget, keep_tail=True),
        current_step=current_step,
        current_observation=truncate_tokens(tokenizer, current_observation, observation_budget),
        available_actions=available_actions,
        history_length=history_length,
    )


class QwenPolicy:
    """Small text-only generation wrapper for Qwen and Qwen2.5-VL checkpoints."""

    def __init__(
        self,
        model_path: str,
        max_response_length: int,
        temperature: float,
        top_p: float,
        device_map: str,
        trust_remote_code: bool,
    ) -> None:
        import torch
        from transformers import AutoConfig, AutoTokenizer

        self.max_response_length = max_response_length
        self.temperature = temperature
        self.top_p = top_p
        self.is_vl = False
        self.processor = None

        config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        architectures = config.architectures or []
        self.is_vl = any("VL" in arch or "Vision" in arch for arch in architectures)

        if self.is_vl:
            from transformers import AutoProcessor

            try:
                from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
            except ImportError:
                from transformers import AutoModelForVision2Seq as ModelClass

            self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=trust_remote_code)
            self.tokenizer = self.processor.tokenizer
            self.model = ModelClass.from_pretrained(
                model_path,
                torch_dtype="auto",
                device_map=device_map,
                trust_remote_code=trust_remote_code,
            )
        else:
            from transformers import AutoModelForCausalLM

            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype="auto",
                device_map=device_map,
                trust_remote_code=trust_remote_code,
            )

        self.model.eval()
        self.torch = torch

    def _first_device(self):
        return next(self.model.parameters()).device

    def _chat_text(self, prompt: str) -> str:
        if self.is_vl:
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        messages = [{"role": "user", "content": prompt}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, prompt: str) -> str:
        text = self._chat_text(prompt)
        if self.is_vl:
            inputs = self.processor(text=[text], padding=True, return_tensors="pt")
            decoder = self.processor.batch_decode
        else:
            inputs = self.tokenizer([text], padding=True, return_tensors="pt")
            decoder = self.tokenizer.batch_decode

        device = self._first_device()
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        input_len = inputs["input_ids"].shape[1]
        do_sample = self.temperature > 0
        generation_kwargs = {
            "max_new_tokens": self.max_response_length,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            generation_kwargs.update({"temperature": self.temperature, "top_p": self.top_p})

        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, **generation_kwargs)
        new_tokens = generated[:, input_len:]
        return decoder(new_tokens, skip_special_tokens=True)[0].strip()


class VllmQwenPolicy:
    """vLLM generation wrapper. Default path for the 4xA100 server."""

    def __init__(
        self,
        model_path: str,
        max_response_length: int,
        temperature: float,
        top_p: float,
        tensor_parallel_size: int,
        gpu_memory_utilization: float,
        dtype: str,
        max_model_len: int,
        trust_remote_code: bool,
    ) -> None:
        from vllm import LLM, SamplingParams

        self.max_response_length = max_response_length
        self.temperature = temperature
        self.top_p = top_p
        self.sampling_params_cls = SamplingParams
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            max_model_len=max_model_len,
            trust_remote_code=trust_remote_code,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def _chat_text(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, prompt: str) -> str:
        sampling_params = self.sampling_params_cls(
            max_tokens=self.max_response_length,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        outputs = self.llm.generate([self._chat_text(prompt)], sampling_params, use_tqdm=False)
        return outputs[0].outputs[0].text.strip()


def build_policy(args):
    if args.inference_backend == "vllm":
        return VllmQwenPolicy(
            args.model_path,
            max_response_length=args.max_response_length,
            temperature=args.temperature,
            top_p=args.top_p,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            trust_remote_code=args.trust_remote_code,
        )
    return QwenPolicy(
        args.model_path,
        max_response_length=args.max_response_length,
        temperature=args.temperature,
        top_p=args.top_p,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )


def resolve_data_file(
    data_root: str | None,
    explicit_path: str | None,
    filename: str | None = None,
    filenames: Sequence[str] | None = None,
) -> str | None:
    if explicit_path:
        return explicit_path
    if not data_root:
        return None
    root = Path(data_root)
    names = tuple(filenames or ((filename,) if filename else ()))
    candidates = []
    for name in names:
        candidates.append(root / "data" / name)
        candidates.append(root / name)
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])


def configure_webshop_imports(data_root: str | None) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    webshop_root = repo_root / "agent_system" / "environments" / "env_package" / "webshop" / "webshop"
    baseline_root = webshop_root / "baseline_models"
    for path in (str(baseline_root), str(webshop_root)):
        if path not in sys.path:
            sys.path.insert(0, path)
    if data_root:
        os.environ["WEBSHOP_DATA_ROOT"] = data_root


def build_webshop_env(args) -> object:
    configure_webshop_imports(args.data_root)
    from web_agent_site.envs import WebAgentTextEnv

    env = WebAgentTextEnv(
        observation_mode=args.state_format,
        get_image=0,
        num_prev_obs=0,
        num_prev_actions=0,
        filter_goals=None,
        limit_goals=-1,
        num_products=args.num_products,
        human_goals=args.human_goals,
        session_prefix=f"{getattr(args, 'split', 'test')}_react_",
        seed=getattr(args, "seed", 0),
        file_path=resolve_data_file(
            args.data_root,
            args.file_path,
            filenames=("items_shuffle.json", "items_shuffle_1000.json"),
        ),
        attr_path=resolve_data_file(
            args.data_root,
            args.attr_path,
            filenames=("items_ins_v2.json", "items_ins_v2_1000.json"),
        ),
    )
    return GigpoNativeWebshopWrapper(env)


class GigpoNativeWebshopWrapper:
    """Expose native WebAgentTextEnv with GiGPO-style observations and info."""

    def __init__(self, env) -> None:
        self.env = env
        self.goal = ""

    def reset(self, idx: int) -> tuple[str, dict]:
        observation, info = self.env.reset(session=idx)
        self.goal = extract_gigpo_task_from_observation(observation)
        formatted_observation = format_gigpo_observation(observation, self.goal)
        return formatted_observation, self._with_gigpo_info(info, raw_reward=0.0, done=False)

    def step(self, action: str) -> tuple[str, float, bool, dict]:
        observation, reward, done, info = self.env.step(action)
        raw_reward = float(reward)
        if not self.goal:
            self.goal = extract_gigpo_task_from_observation(observation)
        formatted_observation = format_gigpo_observation(observation, self.goal)
        wrapped_info = self._with_gigpo_info(info, raw_reward=raw_reward, done=done)
        env_reward = 10.0 if wrapped_info["won"] else 0.0
        return formatted_observation, env_reward, done, wrapped_info

    def close(self) -> None:
        if hasattr(self.env, "close"):
            self.env.close()

    def _with_gigpo_info(self, info: dict, *, raw_reward: float, done: bool) -> dict:
        info = dict(info or {})
        available_info = self.env.get_available_actions()
        info["valid"] = format_paper_webshop_actions(available_info)
        info["available_actions"] = available_info
        info["goal"] = self.goal
        info["task_score"] = raw_reward
        info["score"] = raw_reward * 10.0
        info["won"] = bool(done and raw_reward == 1.0)
        verbose = dict(info.get("verbose", {}) or {})
        verbose["r_harsh"] = info["won"]
        info["verbose"] = verbose
        return info


def normalize_env_server_url(url: str) -> str:
    return url.rstrip("/")


def post_json(url: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"WebShop env server returned HTTP {exc.code}: {body}") from exc


class HttpWebshopEnv:
    """Client for a WebShop env hosted by scripts/webshop_env_rpc_server.py."""

    def __init__(self, server_url: str, timeout: float = 120.0) -> None:
        self.server_url = normalize_env_server_url(server_url)
        self.timeout = timeout

    def reset(self, idx: int) -> tuple[str, dict]:
        response = post_json(f"{self.server_url}/reset", {"idx": idx}, timeout=self.timeout)
        return response["observation"], response["info"]

    def step(self, action: str) -> tuple[str, float, bool, dict]:
        response = post_json(f"{self.server_url}/step", {"action": action}, timeout=self.timeout)
        return response["observation"], response["reward"], response["done"], response["info"]

    def close(self) -> None:
        try:
            post_json(f"{self.server_url}/close", {}, timeout=self.timeout)
        except Exception:
            pass


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


def iter_episode_indices(split: str, start_idx: int, episodes: int) -> Iterable[int]:
    if split == "test":
        base = 0
    elif split == "eval":
        base = 500
    else:
        base = 1500
    for offset in range(episodes):
        yield base + start_idx + offset


def run_episode(env, policy: QwenPolicy, args, idx: int) -> EpisodeResult:
    start_time = time.time()
    observation, info = env.reset(idx)
    goal = info["goal"]
    history: list[tuple[str, str]] = []
    invalid_actions = 0
    reprompts = 0
    score = 0.0
    done = False

    for step in range(args.max_episode_steps):
        available_actions = info["valid"]
        action_history = build_action_history(history, history_length=args.history_length)
        prompt = fit_prompt_to_budget(
            policy.tokenizer,
            task_description=goal,
            step_count=step,
            action_history=action_history,
            current_step=step + 1,
            current_observation=observation,
            available_actions=available_actions,
            history_length=args.history_length,
            max_prompt_length=args.max_prompt_length,
        )
        action, valid, response, step_reprompts = select_action_with_reprompt(
            policy,
            prompt,
            available_actions,
            max_reprompts=args.max_reprompts,
            normalize_action_quotes=args.normalize_action_quotes,
        )
        reprompts += step_reprompts
        if not valid:
            invalid_actions += 1
        step_observation = observation
        step_available_actions = list(available_actions)
        history.append((observation, action))
        observation, reward, done, info = env.step(action)
        score = float(info.get("score", reward))
        if args.trajectory_output:
            write_jsonl(
                args.trajectory_output,
                [
                    build_trajectory_step_record(
                        idx=idx,
                        goal=goal,
                        step=step + 1,
                        observation=step_observation,
                        available_actions=step_available_actions,
                        action_history=action_history,
                        prompt=prompt,
                        response=response,
                        action=action,
                        valid=valid,
                        reprompts=step_reprompts,
                        reward=float(reward),
                        score=score,
                        done=done,
                        next_observation=observation,
                        next_available_actions=info.get("valid", []),
                    )
                ],
            )
        if args.verbose:
            print(
                json.dumps(
                    {
                        "idx": idx,
                        "step": step + 1,
                        "action": action,
                        "valid": valid,
                        "reprompts": step_reprompts,
                        "score": score,
                    }
                )
            )
        if done:
            break

    success = bool(score >= 10.0 or (info.get("verbose", {}) or {}).get("r_harsh", False))
    return EpisodeResult(
        idx=idx,
        goal=goal,
        score=score,
        success=success,
        steps=len(history),
        invalid_actions=invalid_actions,
        reprompts=reprompts,
        elapsed_sec=time.time() - start_time,
    )


def write_jsonl(path: str, rows: Sequence[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(results: Sequence[EpisodeResult]) -> dict:
    n = len(results)
    if n == 0:
        return {"episodes": 0, "success_rate": 0.0, "avg_score": 0.0}
    return {
        "episodes": n,
        "success_rate": sum(result.success for result in results) / n,
        "avg_score": sum(result.score for result in results) / n,
        "avg_steps": sum(result.steps for result in results) / n,
        "invalid_action_rate": sum(result.invalid_actions for result in results)
        / max(1, sum(result.steps for result in results)),
        "avg_reprompts": sum(result.reprompts for result in results) / n,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ReAct + Qwen on WebShop success rate.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--env-server-url", default=None)
    parser.add_argument("--env-server-timeout", type=float, default=120.0)
    parser.add_argument("--file-path", default=None)
    parser.add_argument("--attr-path", default=None)
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--trajectory-output",
        default=None,
        help="Optional JSONL path for per-step trajectory records with prompts and raw model responses.",
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--split", choices=["test", "eval", "train"], default="test")
    parser.add_argument("--history-length", type=int, default=2)
    parser.add_argument("--max-prompt-length", type=int, default=DEFAULT_MAX_PROMPT_LENGTH)
    parser.add_argument("--max-response-length", type=int, default=DEFAULT_MAX_RESPONSE_LENGTH)
    parser.add_argument("--max-episode-steps", type=int, default=15)
    parser.add_argument("--max-reprompts", type=int, default=DEFAULT_MAX_REPROMPTS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument("--inference-backend", choices=["vllm", "transformers"], default="vllm")
    parser.add_argument("--tensor-parallel-size", type=int, default=DEFAULT_TENSOR_PARALLEL_SIZE)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--state-format", default=DEFAULT_STATE_FORMAT)
    parser.add_argument("--human-goals", type=int, default=DEFAULT_HUMAN_GOALS)
    parser.add_argument("--num-products", type=int, default=None)
    parser.add_argument("--click-item-name", type=int, default=DEFAULT_CLICK_ITEM_NAME)
    parser.add_argument("--ban-buy", type=int, default=0)
    quote_group = parser.add_mutually_exclusive_group()
    quote_group.add_argument(
        "--normalize-action-quotes",
        dest="normalize_action_quotes",
        action="store_true",
        help="Strip one matching outer quote pair from extracted actions before env.step.",
    )
    quote_group.add_argument(
        "--no-normalize-action-quotes",
        dest="normalize_action_quotes",
        action="store_false",
        help="Keep extracted actions exactly as GiGPO projection emits them.",
    )
    parser.set_defaults(normalize_action_quotes=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--append", action="store_true", help="Append to output JSONL instead of overwriting it.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    env = (
        HttpWebshopEnv(args.env_server_url, timeout=args.env_server_timeout)
        if args.env_server_url
        else build_webshop_env(args)
    )
    policy = build_policy(args)

    if not args.append:
        output = Path(args.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("", encoding="utf-8")
        if args.trajectory_output:
            trajectory_output = Path(args.trajectory_output)
            trajectory_output.parent.mkdir(parents=True, exist_ok=True)
            trajectory_output.write_text("", encoding="utf-8")

    results: list[EpisodeResult] = []
    for idx in iter_episode_indices(args.split, args.start_idx, args.episodes):
        result = run_episode(env, policy, args, idx)
        results.append(result)
        write_jsonl(args.output_path, [asdict(result)])
        summary = summarize(results)
        print(
            f"idx={idx} score={result.score:.2f} success={int(result.success)} "
            f"running_success_rate={summary['success_rate']:.4f}"
        )

    summary = summarize(results)
    write_jsonl(args.output_path, [{"summary": summary}])
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
