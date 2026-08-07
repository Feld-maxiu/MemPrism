"""VLM Planner for EB-ALFRED with action-name output and retry logic.

Adapted from EmbodiedBench's vlm_planner.py.  Uses EmbodiedBench for model
clients (RemoteModel / CustomModel) and image utilities, but provides our
own prompt construction and action parsing.
"""

import json
import re
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import cv2
import torch
from PIL import Image
from openai import OpenAI

from embodiedbench.planner.planner_config.generation_guide import (
    llm_generation_guide, vlm_generation_guide,
)
from embodiedbench.planner.planner_utils import (
    convert_format_2gemini, local_image_to_data_url, template, template_lang,
)
from embodiedbench.planner.remote_model import RemoteModel
from embodiedbench.planner.custom_model import CustomModel
from embodiedbench.main import logger

from agent_system.event_stream.annotator import EventAnnotator
from agent_system.event_stream.entity_align import attach_images_to_event
from agent_system.event_stream.event_stream import EventStream
from agent_system.event_stream.events import RawEvent
from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_compiler.view_types import (
    ViewAction,
    get_action_by_index,
    validate_action_space_metadata,
)
from agent_system.view_planner.encoder import (
    DEFAULT_MINILM_MODEL_NAME,
    EventWindowSummarizer,
    GLOBAL_STATS_KEYS,
    MiniLMTextEncoder,
    extract_global_stats,
)
from scripts.train_memcompiler_view_planner import ViewPolicyModel


class VLMPlanner:
    def __init__(self, model_name, model_type, actions, system_prompt,
                 examples, n_shot=0, obs_key='head_rgb',
                 chat_history=False, language_only=False, use_feedback=True,
                 multistep=0, tp=1, kwargs=None):
        if kwargs is None:
            kwargs = {}
        self.model_name = model_name
        self.obs_key = obs_key
        self.system_prompt = system_prompt
        self.examples = examples
        self.n_shot = n_shot
        self.chat_history = chat_history
        self.set_actions(actions)
        self.model_type = model_type
        if model_type == 'custom':
            self.model = CustomModel(model_name, language_only)
        else:
            self.model = RemoteModel(model_name, model_type, language_only, tp=tp)

        self.use_feedback = use_feedback
        self.multistep = multistep
        self.planner_steps = 0
        self.output_json_error = 0
        self.language_only = language_only
        self.kwargs = kwargs
        self.action_key = kwargs.pop('action_key', 'action_id')

    # ── action list formatting ──────────────────────────────────

    def set_actions(self, actions):
        self.actions = actions
        self.available_action_str = self._format_action_list(actions)

    @staticmethod
    def _format_action_list(actions):
        parts = []
        for i, a in enumerate(actions):
            parts.append(f'\naction id {i}: {a}')
            if i < len(actions) - 1:
                parts[-1] += ', '
        return ''.join(parts)

    # ── prompt construction ─────────────────────────────────────

    def process_prompt(self, user_instruction, prev_act_feedback=None):
        if prev_act_feedback is None:
            prev_act_feedback = []
        user_instruction = user_instruction.rstrip('.')
        max_id = len(self.actions) - 1

        if len(prev_act_feedback) == 0:
            if self.n_shot >= 1:
                examples_text = '\n\n'.join(
                    f'## Task Execution Example {i}: \n {x}'
                    for i, x in enumerate(self.examples[:self.n_shot]))
                prompt = self.system_prompt.format(
                    max_id, self.available_action_str, examples_text)
            else:
                prompt = self.system_prompt.format(
                    max_id, self.available_action_str, '')
            prompt += f'\n\n## Now the human instruction is: {user_instruction}.'
            prompt += (
                f" Now it is your turn to take an action. You should first "
                f"reason step-by-step about the current situation. This "
                f"reasoning process MUST be enclosed within <think> </think> "
                f"tags. Once you have finished your reasoning, you should "
                f"choose ONE admissible action for the current step and "
                f"present the exact action name from the available actions "
                f"list within <action> </action> tags."
            )
        elif self.chat_history:
            prompt = f'The human instruction is: {user_instruction}.'
            prompt += '\n\n The action history:'
            for i, (aid, fb) in enumerate(prev_act_feedback):
                if self.use_feedback:
                    prompt += (
                        f'\nStep {i}, action id {aid}, '
                        f'{self.actions[aid]}, env feedback: {fb}')
                else:
                    prompt += (
                        f'\nStep {i}, action id {aid}, {self.actions[aid]}')
            prompt += (
                f"\n\n Now it is your turn to take an action. Considering "
                f"the above interaction history and the current image state, "
                f"you should first reason step-by-step about the current "
                f"situation. This reasoning process MUST be enclosed within "
                f"<think> </think> tags. Once you have finished your "
                f"reasoning, you should choose ONE admissible action for the "
                f"current step and present the exact action name from the "
                f"available actions list within <action> </action> tags."
            )
        else:
            if self.n_shot >= 1:
                examples_text = '\n\n'.join(
                    f'## Task Execution Example  {i}: \n {x}'
                    for i, x in enumerate(self.examples[:self.n_shot]))
                prompt = self.system_prompt.format(
                    max_id, self.available_action_str, examples_text)
            else:
                prompt = self.system_prompt.format(
                    max_id, self.available_action_str, '')
            prompt += f'\n\n## Now the human instruction is: {user_instruction}.'
            prompt += '\n\n The action history:'
            for i, (aid, fb) in enumerate(prev_act_feedback):
                if self.use_feedback:
                    prompt += (
                        f'\nStep {i}, action id {aid}, '
                        f'{self.actions[aid]}, env feedback: {fb}')
                else:
                    prompt += (
                        f'\nStep {i}, action id {aid}, {self.actions[aid]}')
            prompt += (
                f"\n\n Now it is your turn to take an action. Considering "
                f"the above interaction history and the current image state, "
                f"you should first reason step-by-step about the current "
                f"situation. This reasoning process MUST be enclosed within "
                f"<think> </think> tags. Once you have finished your "
                f"reasoning, you should choose ONE admissible action for the "
                f"current step and present the exact action name from the "
                f"available actions list within <action> </action> tags."
            )
        return prompt

    # ── image message construction ──────────────────────────────

    def get_message(self, image, prompt, messages=None):
        if messages is None:
            messages = []
        if self.language_only:
            return messages + [{
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            }]
        else:
            if isinstance(image, (list, tuple)):
                content = []
                for i, item in enumerate(image):
                    if isinstance(item, str):
                        image_path = item
                    else:
                        image_path = f'./evaluation/tmp_{os.getpid()}_{len(messages) // 2}_{i}.png'
                        Path(image_path).parent.mkdir(parents=True, exist_ok=True)
                        if hasattr(item, 'save'):
                            item.save(image_path)
                        else:
                            cv2.imwrite(image_path, item)
                    data_url = local_image_to_data_url(image_path=image_path)
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": data_url},
                    })
                content.append({"type": "text", "text": prompt})
            elif isinstance(image, str):
                image_path = image
                if self.multistep:
                    ind = int(image_path.split('step_')[-1].strip('.png'))
                    content = [{"type": "text", "text": prompt}]
                    for i in range(max(ind - self.multistep + 1, 0), ind + 1):
                        prefix = ''.join(image_path.split('step_')[:-1])
                        temp_path = f'{prefix}step_{i}.png'
                        data_url = local_image_to_data_url(image_path=temp_path)
                        content.append({
                            "type": "image_url",
                            "image_url": {"url": data_url},
                        })
                else:
                    data_url = local_image_to_data_url(image_path=image_path)
                    content = [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ]
            else:
                image_path = f'./evaluation/tmp_{os.getpid()}_{len(messages) // 2}.png'
                Path(image_path).parent.mkdir(parents=True, exist_ok=True)
                if hasattr(image, 'save'):
                    image.save(image_path)
                else:
                    cv2.imwrite(image_path, image)
                data_url = local_image_to_data_url(image_path=image_path)
                content = [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ]
            return messages + [{"role": "user", "content": content}]

    # ── lifecycle ───────────────────────────────────────────────

    def reset(self):
        self.episode_messages = []
        self.episode_act_feedback = []
        self.planner_steps = 0
        self.output_json_error = 0
        self.last_unrecognized_action = None
        self._parse_error_streak = 0

    def update_info(self, info, **kwargs):
        """Store (action_id, env_feedback) for the next prompt."""
        self.episode_act_feedback.append([
            info['action_id'],
            info['env_feedback'],
        ])

    # ── action parsing ──────────────────────────────────────────

    def language_to_action(self, output_text):
        """Parse <action>name</action> from model output, with retry logic.

        Matching strategy (in order):
          1. exact string match
          2. case-insensitive match
          3. normalised-whitespace match

        On the first two consecutive failures a correction hint is injected
        into the next prompt (-1 is returned).  On the third consecutive
        failure a random action is chosen as a fallback so the episode can
        continue.
        """
        pattern = r'<action>\s*(.+?)\s*</action>'
        match = re.search(pattern, output_text, re.IGNORECASE | re.DOTALL)
        if match:
            action_name = match.group(1).strip()
            normalized_name = ' '.join(action_name.split())
            canonical_put_down = 'put down the object in hand'
            if (re.fullmatch(r'put down(?: .+)?', normalized_name, re.IGNORECASE)
                    and canonical_put_down in self.actions):
                action_name = canonical_put_down
            # 1. exact
            if action_name in self.actions:
                self._parse_error_streak = 0
                return self.actions.index(action_name)
            # 2. case-insensitive
            al = action_name.lower()
            for i, a in enumerate(self.actions):
                if a.lower() == al:
                    self._parse_error_streak = 0
                    return i
            # 3. normalised whitespace
            an = ' '.join(action_name.split())
            for i, a in enumerate(self.actions):
                if ' '.join(a.split()).lower() == an.lower():
                    self._parse_error_streak = 0
                    return i
            # unrecognised
            self._parse_error_streak += 1
            if self._parse_error_streak < 3:
                print(f'Unrecognized action name: "{action_name}", '
                      f'will retry with correction hint')
                self.last_unrecognized_action = action_name
                return -1
            else:
                print(f'Unrecognized action name: "{action_name}" — '
                      f'3 consecutive parse errors, falling back to random')
                self._parse_error_streak = 0
                self.last_unrecognized_action = None
                return np.random.randint(len(self.actions))
        else:
            print('Failed to parse action tags, will retry')
            self.last_unrecognized_action = '<no action tags found>'
            return -1

    def json_to_action(self, output_text, json_key='executable_plan'):
        return self.language_to_action(output_text)

    # ── inference ───────────────────────────────────────────────

    def act_custom(self, prompt, obs):
        assert isinstance(obs, str)
        out = self.model.respond(prompt, obs)
        logger.debug(f"Model Output:\n{out}\n")
        action = self.json_to_action(out)
        self.planner_steps += 1
        return action, out

    def act(self, observation, user_instruction):
        if isinstance(observation, dict):
            obs = observation.get("image_path") or observation.get(self.obs_key)
            if not obs:
                raise ValueError(
                    "VLMPlanner observation dict must contain a non-empty "
                    f"'image_path' or '{self.obs_key}' value"
                )
        else:
            obs = observation

        prompt = self.process_prompt(
            user_instruction,
            prev_act_feedback=self.episode_act_feedback,
        )

        # correction hint from previous parse failure
        if self.last_unrecognized_action:
            hint = (
                f'\n\n[NOTE] Your previous output action '
                f'"{self.last_unrecognized_action}" was not recognized as a '
                f'valid action. Please choose ONLY from the available actions '
                f'listed above, and output the EXACT action name within '
                f'<action> tags.'
            )
            prompt += hint
            self.last_unrecognized_action = None

        # style template for models without JSON schema support
        if (self.model_type == 'custom'
                or 'claude' in self.model_name
                or 'InternVL' in self.model_name
                or 'Qwen2-VL' in self.model_name
                or 'Qwen2.5-VL' in self.model_name
                or 'Qwen3-VL' in self.model_name):
            style_template = template_lang if self.language_only else template
            if style_template:
                prompt += style_template.format(
                    max_action_id=len(self.actions) - 1)

        if self.model_type == 'custom':
            return self.act_custom(prompt, obs)

        if len(self.episode_messages) == 0:
            self.episode_messages = self.get_message(obs, prompt)
        else:
            if self.chat_history:
                self.episode_messages = self.get_message(
                    obs, prompt, self.episode_messages)
            else:
                self.episode_messages = self.get_message(obs, prompt)

        for entry in self.episode_messages:
            for item in entry['content']:
                if item['type'] == 'text':
                    logger.debug(f"Model Input:\n{item['text']}\n")

        # call model with retry on transient errors
        gemini = ('gemini-1.5-pro' in self.model_name
                  or 'gemini-2.0-flash' in self.model_name)
        try:
            out = self.model.respond(self.episode_messages)
            if gemini:
                time.sleep(15)
        except Exception as e:
            print(f'An unexpected error occurred: {e}')
            delay = 15 if gemini else (20 if self.model_type == 'local' else 60)
            time.sleep(delay)
            out = self.model.respond(self.episode_messages)

        logger.debug(f"Model Output:\n{out}\n")

        if self.chat_history:
            self.episode_messages.append({
                'role': 'assistant',
                'content': [{'type': 'text', 'text': out}],
            })

        action = self.json_to_action(out)
        self.planner_steps += 1
        return action, out


def _load_torch(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _checkpoint_config(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    config = dict(checkpoint.get("config", {}) or {})
    config.setdefault("d_model", 512)
    config.setdefault("obs_dim", 384)
    config.setdefault("goal_dim", 384)
    config.setdefault("n_heads", 8)
    config.setdefault("n_layers", 4)
    config.setdefault("d_feedforward", 1024)
    config.setdefault("dropout", 0.1)
    return config


def _load_policy_model(path: Path, device: torch.device) -> ViewPolicyModel:
    checkpoint = _load_torch(path)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported planner checkpoint format: {path}")
    validate_action_space_metadata(checkpoint, source=str(path))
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
    stats = extract_global_stats(stream)
    return torch.tensor(
        [float(stats.get(key, 0.0)) for key in GLOBAL_STATS_KEYS],
        dtype=torch.float32,
    )


def _truncate_text(text: Any, limit: int) -> str:
    value = "" if text is None else str(text)
    if len(value) <= limit:
        return value
    return value[:limit] + "..."


def _strip_task_line(text: Any) -> str:
    lines = str(text or "").splitlines()
    filtered = [line for line in lines if not line.strip().lower().startswith("task:")]
    return "\n".join(filtered).strip()


class MemPrismVLMPlanner(VLMPlanner):
    """EB-ALFRED planner using MemPrism relational working-memory views.

    The model call and action parser remain inherited from ``VLMPlanner``. The
    prompt keeps only the most recent textual interaction steps and sends the
    current camera frame plus one compiled MemPrism history view.
    """

    def __init__(
        self,
        *args,
        planner_checkpoint: str,
        planner_device: str = "cpu",
        planner_text_model_name: str = DEFAULT_MINILM_MODEL_NAME,
        planner_history_steps: int = 2,
        planner_window_summary_channel: str = "legacy",
        view_save_dir: Optional[str] = None,
        view_save_every: int = 1,
        use_phi_model: bool = True,
        phi_model_name: Optional[str] = None,
        phi_api_base: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.planner_checkpoint = Path(planner_checkpoint).expanduser().resolve()
        self.planner_device = torch.device(planner_device)
        self.view_policy = _load_policy_model(self.planner_checkpoint, self.planner_device)
        encoder_device = "cuda" if self.planner_device.type == "cuda" else "cpu"
        self.text_encoder = MiniLMTextEncoder(
            model_name=planner_text_model_name,
            device=encoder_device,
        )
        self.summarizer = EventWindowSummarizer(
            window_size=8,
            output_dim=128,
            channel=planner_window_summary_channel,
        )
        self.compiler = OpticCompiler()
        self.use_phi_model = bool(use_phi_model)
        self.phi_model_name = phi_model_name or self.model_name
        self.phi_api_base = (
            phi_api_base
            or os.environ.get("PHI_API_BASE")
            or os.environ.get("remote_url")
        )
        self.phi_client = None
        if self.use_phi_model and self.model_type != "custom":
            if not self.phi_api_base:
                raise ValueError(
                    "phi_api_base or PHI_API_BASE is required for remote phi"
                )
            self.phi_client = OpenAI(
                base_url=self.phi_api_base,
                api_key=os.environ.get("OPENAI_API_KEY", "dummy"),
            )
        self.phi_bbox_coordinate_space = (
            "normalized_1000"
            if "qwen3.5" in self.phi_model_name.lower()
            else "absolute_pixels"
        )
        if self.use_phi_model:
            self.annotator = EventAnnotator(
                multimodal_model_fn=self._run_phi_vlm,
                model_first=True,
                bbox_coordinate_space=self.phi_bbox_coordinate_space,
            )
        else:
            self.annotator = EventAnnotator()
        self.history_steps_to_keep = max(0, int(planner_history_steps))
        self.view_save_dir = Path(view_save_dir) if view_save_dir else Path("/tmp/memcompiler_eb_alfred_views")
        self.view_save_every = max(0, int(view_save_every))

    def reset(self):
        super().reset()
        self.event_stream = EventStream(batch_size=1)
        self.text_history: List[Dict[str, Any]] = []
        self._pending_event: Optional[Dict[str, Any]] = None
        self._step_idx = 0
        self._attempt_idx = 0
        self._episode_idx = getattr(self, "_episode_idx", 0) + 1
        audit_root = Path(getattr(
            self,
            "view_save_dir",
            "/tmp/memcompiler_eb_alfred_views",
        )) / "structured_events"
        audit_root.mkdir(parents=True, exist_ok=True)
        self.structured_event_log_path = (
            audit_root / f"episode_{self._episode_idx:04d}.jsonl"
        )
        self.structured_event_log_path.write_text("", encoding="utf-8")
        self.view_action_attempt_counts: Dict[str, int] = {}
        self.view_action_executed_counts: Dict[str, int] = {}
        self.phi_bbox_total = 0
        self.phi_valid_crop_total = 0
        self.phi_steps_with_bbox = 0
        self.phi_steps_with_crop = 0

    def _run_phi_vlm(self, images, prompt: str) -> str:
        if self.phi_client is None:
            image = images[-1] if isinstance(images, (list, tuple)) else images
            return self.model.respond(prompt, image)
        messages = self.get_message(images, prompt)
        if not self.language_only:
            messages = convert_format_2gemini(messages)
        response = self.phi_client.chat.completions.create(
            model=self.phi_model_name,
            messages=messages,
            temperature=0,
            max_tokens=512,
            timeout=60,
        )
        return response.choices[0].message.content or ""

    def _predict_view_action(self, observation_text: str, goal: str) -> Tuple[ViewAction, int]:
        obs_embed = self.text_encoder.encode(observation_text).to(self.planner_device)
        goal_embed = self.text_encoder.encode(goal).to(self.planner_device)
        features = {
            "obs_embed": obs_embed.unsqueeze(0),
            "goal_embed": goal_embed.unsqueeze(0),
            "window_summary": self.summarizer.summarize(
                self.event_stream, env_idx=0).unsqueeze(0),
            "global_stats": _global_stats_tensor(self.event_stream).unsqueeze(0),
        }
        batch = {key: value.to(self.planner_device) for key, value in features.items()}
        with torch.no_grad():
            logits = self.view_policy(batch)
            action_idx = int(logits.argmax(dim=-1).item())
        return get_action_by_index(action_idx), action_idx

    def _save_view_image(
        self,
        image: Image.Image,
        action_idx: int,
        attempt_idx: int,
    ) -> str:
        filename = (
            f"attempt_{attempt_idx:04d}_step_{self._step_idx:04d}_"
            f"a{action_idx:03d}.png"
        )
        should_keep = (
            self.view_save_every > 0
            and self._step_idx % self.view_save_every == 0
        )
        root = self.view_save_dir if should_keep else Path(
            "/tmp/memcompiler_eb_alfred_model_views"
        )
        model_dir = root / f"episode_{self._episode_idx:04d}"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / filename
        image.save(model_path)
        return str(model_path)

    def _write_structured_event_audit(
        self,
        raw: RawEvent,
        structured: Any,
        pending: Dict[str, Any],
        info: Dict[str, Any],
        post_action_image_path: Any,
    ) -> None:
        """Persist one Phi decision and its finalized StructuredEvent."""
        record = {
            "step_idx": self._step_idx,
            "action": raw.a_t,
            "reward": raw.r_t,
            "before_action_text": (
                raw.o_t.get("text", "") if isinstance(raw.o_t, dict)
                else raw.o_t
            ),
            "result_observation_text": raw.y_t,
            "env_feedback": info.get("env_feedback", ""),
            "before_action_image_path": str(
                pending.get("raw_image_path") or ""
            ),
            "post_action_image_path": str(post_action_image_path or ""),
            "phi_image_phase": raw.m_t.get("image_phase", ""),
            "before_frame_hash": raw.m_t.get("before_frame_hash", ""),
            "post_frame_hash": raw.m_t.get("post_frame_hash", ""),
            "metadata_fingerprint": raw.m_t.get(
                "metadata_fingerprint",
                "",
            ),
            "frame_refresh_count": raw.m_t.get(
                "frame_refresh_count",
                0,
            ),
            "stale_frame": bool(raw.m_t.get("stale_frame", False)),
            "grounding_skipped_reason": raw.m_t.get(
                "grounding_skipped_reason",
                "",
            ),
            "phi_bbox_coordinate_space": getattr(
                self.annotator,
                "_bbox_coordinate_space",
                "absolute_pixels",
            ),
            "environment": {
                "last_action_success": info.get("last_action_success"),
                "task_success": info.get("task_success"),
                "task_progress": info.get("task_progress"),
                "env_step": info.get("env_step"),
            },
            "phi_prompt": getattr(self.annotator, "_last_model_prompt", ""),
            "phi_response": getattr(
                self.annotator,
                "_last_model_response",
                None,
            ),
            "phi_semantic_prompt": getattr(
                self.annotator,
                "_last_semantic_prompt",
                getattr(self.annotator, "_last_model_prompt", ""),
            ),
            "phi_semantic_response": getattr(
                self.annotator,
                "_last_semantic_response",
                getattr(self.annotator, "_last_model_response", None),
            ),
            "phi_grounding_prompt": getattr(
                self.annotator,
                "_last_grounding_prompt",
                "",
            ),
            "phi_grounding_response": getattr(
                self.annotator,
                "_last_grounding_response",
                None,
            ),
            "phi_grounding_candidates": getattr(
                self.annotator,
                "_last_grounding_candidates",
                [],
            ),
            "phi_bbox_rejections": getattr(
                self.annotator,
                "_last_bbox_rejections",
                [],
            ),
            "structured_event": (
                structured.to_dict()
                if hasattr(structured, "to_dict")
                else str(structured)
            ),
        }
        try:
            with self.structured_event_log_path.open(
                "a",
                encoding="utf-8",
            ) as handle:
                handle.write(
                    json.dumps(record, ensure_ascii=False, default=str) + "\n"
                )
        except Exception as exc:
            logger.warning(f"Failed to write StructuredEvent audit: {exc}")

    def _format_recent_text_history(self) -> str:
        if not self.text_history or self.history_steps_to_keep <= 0:
            return "(none)"
        recent = self.text_history[-self.history_steps_to_keep:]
        lines = []
        for item in recent:
            lines.append(
                "\n".join([
                    f"Step {item['step']}:",
                    f"action: {item['action']}",
                    f"env feedback: {_truncate_text(item.get('feedback', ''), 600)}",
                    f"resulting observation: {_truncate_text(item.get('result_observation', ''), 900)}",
                ])
            )
        return "\n\n".join(lines)

    def _process_memprism_prompt(
        self,
        user_instruction: str,
        observation_text: str,
    ) -> str:
        user_instruction = user_instruction.rstrip('.')
        max_id = len(self.actions) - 1
        if self.n_shot >= 1:
            examples_text = '\n\n'.join(
                f'## Task Execution Example {i}: \n {x}'
                for i, x in enumerate(self.examples[:self.n_shot]))
        else:
            examples_text = ''
        prompt = self.system_prompt.format(max_id, self.available_action_str, examples_text)
        current_observation = _strip_task_line(observation_text) or observation_text
        prompt += (
            f'\n\n## Current task and observation:\n'
            f'Task: {user_instruction}.\n'
            f'Current observation:\n{_truncate_text(current_observation, 1800)}'
        )
        prompt += (
            "\n\n## Recent text interaction history (last 2 executed steps only):\n"
            f"{self._format_recent_text_history()}"
        )
        prompt += (
            "\n\nThe first attached image is the current camera observation. "
            "The second attached image shows a compact visual summary of "
            "part of the recent interaction history."
        )
        prompt += (
            f"\n\n Now it is your turn to take an action. Considering the "
            f"current task, current textual observation, current camera "
            f"image, recent text interaction history, and attached history "
            f"image, you should first reason step-by-step about the current "
            f"situation. This reasoning "
            f"process MUST be enclosed within <think> </think> tags. Once "
            f"you have finished your reasoning, choose ONE admissible "
            f"action for the current step and present the exact action name "
            f"from the available actions list within <action> </action> "
            f"tags."
        )
        return prompt

    def _process_memcompiler_prompt(
        self,
        user_instruction: str,
        observation_text: str,
    ) -> str:
        """Compatibility wrapper for the pre-MemPrism method name."""
        return self._process_memprism_prompt(user_instruction, observation_text)

    def act(self, observation, user_instruction):
        attempt_idx = self._attempt_idx
        self._attempt_idx += 1
        if isinstance(observation, dict):
            obs_image_path = observation.get("image_path") or observation.get(self.obs_key)
            observation_text = observation.get("observation_text") or ""
        else:
            obs_image_path = observation
            observation_text = ""

        view_action, action_idx = self._predict_view_action(observation_text, user_instruction)
        view_key = (
            f"{action_idx}:{view_action.view_type.name}/"
            f"{view_action.scope.time_window.name}/"
            f"{view_action.scope.outcome_filter.name}/"
            f"{view_action.granularity.name}"
        )
        self.view_action_attempt_counts[view_key] = (
            self.view_action_attempt_counts.get(view_key, 0) + 1
        )
        view_image = self.compiler.compile(
            stream=self.event_stream,
            view_action=view_action,
            env_idx=0,
            observation=observation_text,
            task_goal=user_instruction,
        )
        view_path = self._save_view_image(view_image, action_idx, attempt_idx)
        images_for_model = [obs_image_path, view_path]

        prompt = self._process_memprism_prompt(
            user_instruction=user_instruction,
            observation_text=observation_text,
        )
        if self.last_unrecognized_action:
            prompt += (
                f'\n\n[NOTE] Your previous output action '
                f'"{self.last_unrecognized_action}" was not recognized as a '
                f'valid action. Please choose ONLY from the available actions '
                f'listed above, and output the EXACT action name within '
                f'<action> tags.'
            )
            self.last_unrecognized_action = None

        if (self.model_type == 'custom'
                or 'claude' in self.model_name
                or 'InternVL' in self.model_name
                or 'Qwen2-VL' in self.model_name
                or 'Qwen2.5-VL' in self.model_name
                or 'Qwen3-VL' in self.model_name):
            style_template = template_lang if self.language_only else template
            if style_template:
                prompt += style_template.format(max_action_id=len(self.actions) - 1)

        if self.model_type == 'custom':
            action, out = self.act_custom(prompt, obs_image_path)
        else:
            self.episode_messages = self.get_message(images_for_model, prompt)
            for entry in self.episode_messages:
                for item in entry['content']:
                    if item['type'] == 'text':
                        logger.debug(f"Model Input:\n{item['text']}\n")
            try:
                out = self.model.respond(self.episode_messages)
            except Exception as e:
                print(f'An unexpected error occurred: {e}')
                time.sleep(60 if self.model_type != 'local' else 20)
                out = self.model.respond(self.episode_messages)
            logger.debug(f"Model Output:\n{out}\n")
            action = self.json_to_action(out)
            self.planner_steps += 1

        self._pending_event = {
            "observation_text": observation_text,
            "raw_image_path": obs_image_path,
            "action_id": action,
            "view_action": view_key,
            "view_path": view_path,
        }
        return action, out

    def update_info(self, info, result_observation_text=None, reward=0.0, **kwargs):
        super().update_info(info)
        pending = self._pending_event or {}
        action_id = info.get("action_id", pending.get("action_id", -1))
        post_action_image_path = kwargs.get("post_action_image_path")
        if not isinstance(action_id, int) or action_id < 0 or action_id >= len(self.actions):
            self._pending_event = None
            return
        action_name = self.actions[action_id]
        feedback = info.get("env_feedback", "")
        result_text = result_observation_text or feedback
        view_key = pending.get("view_action", "")
        if view_key:
            self.view_action_executed_counts[view_key] = (
                self.view_action_executed_counts.get(view_key, 0) + 1
            )
        raw_observation = kwargs.get(
            "before_observation_text",
            pending.get("observation_text", ""),
        )
        raw_image = None
        raw_metadata = {
            "step_idx": self._step_idx,
            "timestamp": time.time(),
            "before_frame_hash": info.get("before_frame_hash", ""),
            "post_frame_hash": info.get("post_frame_hash", ""),
            "metadata_fingerprint": info.get(
                "metadata_fingerprint",
                "",
            ),
            "frame_refresh_count": int(
                info.get("frame_refresh_count", 0) or 0
            ),
            "stale_frame": bool(info.get("stale_frame", False)),
            "grounding_skipped_reason": info.get(
                "grounding_skipped_reason",
                "",
            ),
            "skip_visual_grounding": bool(
                info.get("stale_frame", False)
            ),
            "task_goal": kwargs.get("task_goal", ""),
            "dataset": "eb_alfred",
            "action_label": action_name,
            "env_feedback": feedback,
            "view_action": pending.get("view_action", ""),
            "view_path": pending.get("view_path", ""),
            "last_action_success": info.get("last_action_success"),
            "before_action_image_path": str(
                pending.get("raw_image_path") or ""
            ),
            "post_action_image_path": str(post_action_image_path or ""),
        }
        if self.use_phi_model and post_action_image_path:
            try:
                raw_image = Image.open(post_action_image_path).convert("RGB")
            except Exception as exc:
                logger.warning(
                    f"Failed to load post-action image for Phi: {exc}"
                )
                raw_image = None
            if isinstance(raw_image, Image.Image):
                raw_observation = {
                    "text": raw_observation,
                    "image": raw_image,
                }
                raw_metadata["multimodal"] = True
                raw_metadata["image_phase"] = "post_action"
        raw = RawEvent(
            o_t=raw_observation,
            a_t=action_name,
            y_t=result_text,
            r_t=float(reward or 0.0),
            m_t=raw_metadata,
        )
        if hasattr(self.annotator, "set_delta_key_history"):
            self.annotator.set_delta_key_history(
                self.event_stream.get_key_set(0)
            )
        structured = self.annotator(raw)
        if isinstance(raw_image, Image.Image):
            attach_images_to_event(
                structured,
                obs_image=raw_image,
                margin=4,
                min_size=2,
            )
        bbox_count = len(getattr(structured, "entities", []) or [])
        crop_count = len(getattr(structured, "entity_images", {}) or {})
        self.phi_bbox_total += bbox_count
        self.phi_valid_crop_total += crop_count
        self.phi_steps_with_bbox += int(bbox_count > 0)
        self.phi_steps_with_crop += int(crop_count > 0)
        self.event_stream.append(raw, structured, env_idx=0)
        self._write_structured_event_audit(
            raw,
            structured,
            pending,
            info,
            post_action_image_path,
        )
        self.text_history.append({
            "step": self._step_idx,
            "action": action_name,
            "feedback": feedback,
            "result_observation": result_text,
        })
        self._step_idx += 1
        self._pending_event = None


# Backward-compatible class name used by existing scripts and checkpoints.
MemCompilerVLMPlanner = MemPrismVLMPlanner
