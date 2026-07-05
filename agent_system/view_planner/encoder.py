# Copyright 2026 MemCompiler Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Enc: Lightweight Transformer encoder  (Section 2.6)

Inputs:  o_t summary, task goal g, sliding-window summary from E_{≤t},
         global statistics (failure rate, active entity set)
Output:  z_t ∈ R^d  (compact representation for the planner heads)

Design constraint: does NOT ingest the full event stream — only summaries
and statistics.  This keeps encoder cost O(B) independent of |E_{≤t}|.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from agent_system.event_stream.event_stream import EventStream
from agent_system.event_stream.events import OutcomeType

DEFAULT_MINILM_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MINILM_CACHE_FOLDER = "/home/Administrator/models"
WINDOW_SUMMARY_CHANNELS = ("legacy", "action_frequency")
GLOBAL_STATS_KEYS = [
    "failure_ratio",
    "state_change_ratio",
    "unique_entities_norm",
    "total_steps_norm",
    "recent_entity_hash",
    "recent_exception_streak",
    "recent_no_change_streak",
    "recent_state_update_density",
]


class MiniLMTextEncoder:
    def __init__(
        self,
        model_name: str = DEFAULT_MINILM_MODEL_NAME,
        device: Optional[str] = None,
        max_seq_length: int = 256,
        normalize_embeddings: bool = True,
        cache_folder: str = DEFAULT_MINILM_CACHE_FOLDER,
    ):
        import os as _os

        _os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        _os.environ.setdefault("HF_HUB_OFFLINE", "1")
        _os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings

        local_path = None
        model_name = _os.path.expanduser(model_name)
        cache_folder = _os.path.expanduser(cache_folder)

        def _is_model_dir(path: str) -> bool:
            return _os.path.isdir(path) and _os.path.isfile(_os.path.join(path, "config.json"))

        # Prefer an explicit local model directory when one is provided.
        if _is_model_dir(model_name):
            local_path = model_name

        # Next support repo-like local folders such as
        # /home/Administrator/models/sentence-transformers/all-MiniLM-L6-v2.
        if local_path is None:
            direct_local = _os.path.join(cache_folder, self.model_name)
            if _is_model_dir(direct_local):
                local_path = direct_local

        # Finally, fall back to the Hugging Face snapshot cache layout.
        if local_path is None:
            model_slug = self.model_name.replace("/", "--")
            snapshot_base = _os.path.join(cache_folder, f"models--{model_slug}", "snapshots")
            if _os.path.isdir(snapshot_base):
                snapshots = sorted(_os.listdir(snapshot_base))
                for snap in reversed(snapshots):
                    snap_path = _os.path.join(snapshot_base, snap)
                    if _is_model_dir(snap_path):
                        local_path = snap_path
                        break

        if local_path is not None:
            self.model = SentenceTransformer(local_path, device=device)
        else:
            self.model = SentenceTransformer(self.model_name, device=device, cache_folder=cache_folder)
        self.model.max_seq_length = max_seq_length
        self.model.eval()
        self.embedding_dim = int(self.model.get_embedding_dimension())

    def _normalize_text(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        return str(value)

    def encode(self, text: Any) -> torch.Tensor:
        normalized = self._normalize_text(text)
        with torch.no_grad():
            embedding = self.model.encode(
                [normalized],
                convert_to_tensor=True,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=False,
            )
        return embedding[0].detach().cpu().to(dtype=torch.float32)

    def batch_encode(self, texts: List[Any]) -> torch.Tensor:
        if not texts:
            return torch.empty(0, self.embedding_dim, dtype=torch.float32)
        normalized = [self._normalize_text(text) for text in texts]
        with torch.no_grad():
            embeddings = self.model.encode(
                normalized,
                convert_to_tensor=True,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=False,
            )
        return embeddings.detach().cpu().to(dtype=torch.float32)


def _stable_unit_hash(text: str) -> float:
    if not text:
        return 0.0
    digest = hashlib.md5(text.encode("utf-8")).digest()
    integer = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return (integer / float(2**64 - 1)) * 2.0 - 1.0


def extract_global_stats(
    stream: EventStream,
    env_idx: int = 0,
    window: int = 64,
) -> Dict[str, float]:
    raw_events, structured_events = stream.get_env_stream(env_idx)
    n = len(raw_events)
    if n == 0:
        return {key: 0.0 for key in GLOBAL_STATS_KEYS}

    start = max(0, n - window)
    total = 0
    exceptions = 0
    state_updates = 0
    entities: set = set()
    recent_entity = ""
    exception_streak = 0
    no_change_streak = 0

    for i in range(start, n):
        total += 1
        se = structured_events[i] if i < len(structured_events) else None
        if se is None:
            exception_streak = 0
            no_change_streak = 0
            continue

        outcome_type = getattr(se, "outcome_type", None)
        entity = getattr(se, "entity", None)

        if outcome_type == OutcomeType.EXCEPTION:
            exceptions += 1
            exception_streak += 1
        else:
            exception_streak = 0

        if outcome_type == OutcomeType.STATE_UPDATE:
            state_updates += 1

        if outcome_type == OutcomeType.NO_OBSERVED_CHANGE:
            no_change_streak += 1
        else:
            no_change_streak = 0

        if entity:
            entities.add(entity)
            recent_entity = entity

    total_float = float(max(total, 1))
    return {
        "failure_ratio": exceptions / total_float,
        "state_change_ratio": state_updates / total_float,
        "unique_entities_norm": min(len(entities) / total_float, 1.0),
        "total_steps_norm": min(total / window, 1.0),
        "recent_entity_hash": _stable_unit_hash(recent_entity),
        "recent_exception_streak": min(exception_streak / total_float, 1.0),
        "recent_no_change_streak": min(no_change_streak / total_float, 1.0),
        "recent_state_update_density": state_updates / total_float,
    }


class EventWindowSummarizer:
    def __init__(self, window_size: int = 8, output_dim: int = 128, channel: str = "legacy"):
        if channel not in WINDOW_SUMMARY_CHANNELS:
            raise ValueError(f"channel must be one of {WINDOW_SUMMARY_CHANNELS}, got {channel!r}")
        self.window_size = window_size
        self.output_dim = output_dim
        self.channel = channel

    @staticmethod
    def _normalize_action_signature(action: Any) -> str:
        if action is None:
            return ""
        if isinstance(action, dict):
            for key in ("op", "action_type", "type"):
                value = action.get(key)
                if value not in (None, ""):
                    return " ".join(str(value).strip().lower().split())
        text = str(action).strip().lower()
        if not text:
            return ""
        try:
            parsed = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            parsed = None
        if isinstance(parsed, dict):
            for key in ("op", "action_type", "type"):
                value = parsed.get(key)
                if value not in (None, ""):
                    return " ".join(str(value).strip().lower().split())
        match = re.search(r"\b(click|type|select|hover|press|navigate|scroll|submit)\b", text)
        if match:
            return match.group(1)
        return " ".join(text.split())

    @staticmethod
    def _primary_action_index(act_type: Optional[str]) -> Optional[int]:
        if act_type is None:
            return None
        order = [
            "click",
            "input",
            "modify",
            "submit",
            "retrieve",
            "fix",
            "navigate",
            "other",
        ]
        try:
            return order.index(act_type)
        except ValueError:
            return order.index("other")

    def _legacy_action_features(
        self,
        structured_events: List[Any],
        start: int,
        n: int,
        total: int,
    ) -> tuple[List[float], List[float]]:
        act_counts = [0.0] * 8
        action_transition_counts = [[0.0] * 8 for _ in range(8)]
        previous_action_index: Optional[int] = None

        for i in range(start, n):
            se = structured_events[i] if i < len(structured_events) else None
            if se is None:
                previous_action_index = None
                continue
            if hasattr(se, "act_type") and se.act_type is not None:
                act = se.act_type
                if act == "click":
                    act_counts[0] += 1
                if act == "input":
                    act_counts[1] += 1
                if act == "modify":
                    act_counts[2] += 1
                if act == "submit":
                    act_counts[3] += 1
                if act == "retrieve":
                    act_counts[4] += 1
                if act == "fix":
                    act_counts[5] += 1
                if act == "navigate":
                    act_counts[6] += 1
                if act == "other":
                    act_counts[7] += 1
                current_action_index = self._primary_action_index(act)
                if previous_action_index is not None and current_action_index is not None:
                    action_transition_counts[previous_action_index][current_action_index] += 1.0
                previous_action_index = current_action_index
            else:
                previous_action_index = None

        act_features = [c / total for c in act_counts]
        transition_features = [value / max(1, total - 1) for row in action_transition_counts for value in row]
        return act_features, transition_features

    def _action_frequency_features(
        self,
        raw_events: List[Any],
        start: int,
        n: int,
        total: int,
    ) -> List[float]:
        recent_actions: List[str] = []
        for i in range(start, n):
            raw = raw_events[i] if i < len(raw_events) else None
            if raw is None:
                continue
            action_key = self._normalize_action_signature(getattr(raw, "a_t", None))
            if action_key:
                recent_actions.append(action_key)

        action_counts = Counter(recent_actions)
        top_action_freqs = sorted(
            (count / total for count in action_counts.values()),
            reverse=True,
        )[:8]
        if len(top_action_freqs) < 8:
            top_action_freqs.extend([0.0] * (8 - len(top_action_freqs)))
        return top_action_freqs

    def summarize(
        self,
        stream: EventStream,
        env_idx: int = 0,
    ) -> torch.Tensor:
        raw_events, structured_events = stream.get_env_stream(env_idx)
        n = len(raw_events)
        start = max(0, n - self.window_size)

        outcome_counts = [0.0] * 3
        entity_list: List[str] = []
        delta_count = 0.0
        exception_streak = 0.0
        no_change_streak = 0.0
        max_exception_streak = 0.0
        max_no_change_streak = 0.0
        recency_weighted_change = 0.0
        recency_weighted_exception = 0.0
        step_weights = 0.0
        total = max(1, n - start)

        for relative_index, i in enumerate(range(start, n), start=1):
            se = structured_events[i] if i < len(structured_events) else None
            if se is None:
                exception_streak = 0.0
                no_change_streak = 0.0
                continue

            if hasattr(se, "outcome_type") and se.outcome_type is not None:
                out = se.outcome_type
                if out == OutcomeType.EXCEPTION:
                    outcome_counts[0] += 1
                    exception_streak += 1.0
                    max_exception_streak = max(max_exception_streak, exception_streak)
                    no_change_streak = 0.0
                elif out == OutcomeType.STATE_UPDATE:
                    outcome_counts[1] += 1
                    exception_streak = 0.0
                    no_change_streak = 0.0
                elif out == OutcomeType.NO_OBSERVED_CHANGE:
                    outcome_counts[2] += 1
                    no_change_streak += 1.0
                    max_no_change_streak = max(max_no_change_streak, no_change_streak)
                    exception_streak = 0.0
                else:
                    exception_streak = 0.0
                    no_change_streak = 0.0
            else:
                exception_streak = 0.0
                no_change_streak = 0.0

            if hasattr(se, "entity") and se.entity:
                entity_list.append(se.entity)

            has_delta = bool(hasattr(se, "delta_s") and se.delta_s)
            if has_delta:
                delta_count += 1.0

            weight = relative_index / total
            step_weights += weight
            if has_delta:
                recency_weighted_change += weight
            if getattr(se, "outcome_type", None) == OutcomeType.EXCEPTION:
                recency_weighted_exception += weight

        features: List[float] = []
        legacy_transition_features: List[float] = []
        if self.channel == "legacy":
            legacy_action_features, legacy_transition_features = self._legacy_action_features(
                structured_events,
                start,
                n,
                total,
            )
            features.extend(legacy_action_features)
        else:
            features.extend(self._action_frequency_features(raw_events, start, n, total))
        features.extend(c / total for c in outcome_counts)
        features.extend([
            len(set(entity_list)) / max(1, total),
            min(len(entity_list) / max(1, total), 1.0),
            delta_count / total,
            max_exception_streak / total,
            max_no_change_streak / total,
            recency_weighted_change / max(step_weights, 1e-6),
            recency_weighted_exception / max(step_weights, 1e-6),
        ])
        if self.channel == "legacy":
            # Keep the original legacy layout stable for old checkpoints:
            # action counts, outcome/stat features, then transition features.
            features.extend(legacy_transition_features)

        vec = torch.tensor(features, dtype=torch.float32)
        if vec.numel() < self.output_dim:
            vec = F.pad(vec, (0, self.output_dim - vec.numel()))
        else:
            vec = vec[: self.output_dim]

        return vec


class ViewEncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 4,
        d_feedforward: int = 1024,
        dropout: float = 0.1,
        max_len: int = 64,
        obs_dim: int = 384,
        goal_dim: int = 384,
        window_dim: int = 128,
        stats_dim: int = len(GLOBAL_STATS_KEYS),
    ):
        super().__init__()
        self.d_model = d_model
        self.obs_dim = obs_dim
        self.goal_dim = goal_dim
        self.window_dim = window_dim
        self.stats_dim = stats_dim

        self.obs_proj = nn.Linear(obs_dim, d_model)
        self.goal_proj = nn.Linear(goal_dim, d_model)
        self.window_proj = nn.Linear(window_dim, d_model)
        self.stats_proj = nn.Linear(stats_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        self.pos_encoding = PositionalEncoding(d_model, dropout, max_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        obs_embed: torch.Tensor,
        goal_embed: torch.Tensor,
        window_summary: torch.Tensor,
        global_stats: torch.Tensor,
    ) -> torch.Tensor:
        if obs_embed.dim() != 2 or obs_embed.shape[-1] != self.obs_dim:
            raise ValueError(f"obs_embed must have shape (B, {self.obs_dim}), got {tuple(obs_embed.shape)}")
        if goal_embed.dim() != 2 or goal_embed.shape[-1] != self.goal_dim:
            raise ValueError(f"goal_embed must have shape (B, {self.goal_dim}), got {tuple(goal_embed.shape)}")
        if window_summary.dim() != 2 or window_summary.shape[-1] != self.window_dim:
            raise ValueError(f"window_summary must have shape (B, {self.window_dim}), got {tuple(window_summary.shape)}")
        if global_stats.dim() != 2 or global_stats.shape[-1] != self.stats_dim:
            raise ValueError(f"global_stats must have shape (B, {self.stats_dim}), got {tuple(global_stats.shape)}")

        o = self.obs_proj(obs_embed).unsqueeze(1)
        g = self.goal_proj(goal_embed).unsqueeze(1)
        w = self.window_proj(window_summary).unsqueeze(1)
        s = self.stats_proj(global_stats).unsqueeze(1)

        batch_size = obs_embed.shape[0]
        cls = self.cls_token.expand(batch_size, -1, -1)
        seq = torch.cat([cls, o, g, w, s], dim=1)
        seq = self.pos_encoding(seq)
        encoded = self.transformer(seq)
        z = encoded[:, 0, :]
        z = self.output_proj(z)
        return self.norm(z)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
