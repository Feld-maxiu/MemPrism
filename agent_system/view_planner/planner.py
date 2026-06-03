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

"""pi_view: lightweight categorical planner over the 144 view actions.

The trainable policy is a single 144-way categorical distribution over the
full T x S x G action space. Diagnostic marginals are derived from the joint
logits and are exposed separately so training and inference stay anchored on
the same joint action distribution.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from agent_system.view_compiler.view_types import (
    ALL_VIEW_ACTIONS,
    ViewAction,
    ViewScope,
    encode_granularity,
    encode_scope,
    encode_view_type,
    get_action_by_index,
    get_action_space_size,
    get_num_granularities,
    get_num_scope_classes,
    get_num_view_types,
)


class MLPBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.norm(x))


class ViewPlanner(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        entity_hint_dim: int = 64,
        num_blocks: int = 3,
    ):
        super().__init__()

        self.d_model = d_model
        self.hidden_dim = hidden_dim or (2 * d_model)
        self.num_blocks = num_blocks
        self.num_view_types = get_num_view_types()
        self.num_scopes = get_num_scope_classes()
        self.num_granularities = get_num_granularities()
        self.num_actions = get_action_space_size()
        self.entity_hint_dim = entity_hint_dim

        blocks = [MLPBlock(d_model, self.hidden_dim, dropout) for _ in range(num_blocks)]
        self.shared = nn.Sequential(*blocks)
        self.pre_head_norm = nn.LayerNorm(d_model)
        self.head_action = nn.Linear(d_model, self.num_actions)
        self.entity_hint_head = nn.Linear(d_model, entity_hint_dim)

        tau_index = torch.tensor(
            [encode_view_type(a.view_type) for a in ALL_VIEW_ACTIONS],
            dtype=torch.long,
        )
        sigma_index = torch.tensor(
            [encode_scope(a.scope) for a in ALL_VIEW_ACTIONS],
            dtype=torch.long,
        )
        gamma_index = torch.tensor(
            [encode_granularity(a.granularity) for a in ALL_VIEW_ACTIONS],
            dtype=torch.long,
        )
        self.register_buffer("_tau_index", tau_index, persistent=False)
        self.register_buffer("_sigma_index", sigma_index, persistent=False)
        self.register_buffer("_gamma_index", gamma_index, persistent=False)

    def _joint_logits_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        return self.head_action(self.pre_head_norm(h))

    def _marginal_logits(
        self,
        joint_logits: torch.Tensor,
        axis_index: torch.Tensor,
        num_classes: int,
    ) -> torch.Tensor:
        return torch.stack(
            [
                torch.logsumexp(joint_logits[:, axis_index == i], dim=-1)
                for i in range(num_classes)
            ],
            dim=-1,
        )

    def _forward_hidden(self, z_t: torch.Tensor) -> torch.Tensor:
        if z_t.dim() == 1:
            z_t = z_t.unsqueeze(0)
        return self.shared(z_t)

    def forward_joint_logits(self, z_t: torch.Tensor) -> torch.Tensor:
        h = self._forward_hidden(z_t)
        return self._joint_logits_from_hidden(h)

    def forward_diagnostics(
        self,
        z_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self._forward_hidden(z_t)
        joint_logits = self._joint_logits_from_hidden(h)
        logits_tau = self._marginal_logits(joint_logits, self._tau_index, self.num_view_types)
        logits_sigma = self._marginal_logits(joint_logits, self._sigma_index, self.num_scopes)
        logits_gamma = self._marginal_logits(joint_logits, self._gamma_index, self.num_granularities)
        entity_hint = self.entity_hint_head(self.pre_head_norm(h))
        return logits_tau, logits_sigma, logits_gamma, entity_hint

    def forward(
        self,
        z_t: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_joint_logits(z_t)

    def diagnostic_dict(self, z_t: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits_tau, logits_sigma, logits_gamma, entity_hint = self.forward_diagnostics(z_t)
        return {
            "logits_tau": logits_tau,
            "logits_sigma": logits_sigma,
            "logits_gamma": logits_gamma,
            "entity_hint": entity_hint,
        }

    def action_log_probs(self, z_t: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self.forward_joint_logits(z_t), dim=-1)

    def action_probs(self, z_t: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward_joint_logits(z_t), dim=-1)

    def log_prob_actions(
        self,
        z_t: torch.Tensor,
        action_indices: torch.Tensor,
    ) -> torch.Tensor:
        if z_t.dim() == 1:
            z_t = z_t.unsqueeze(0)
        if action_indices.dim() == 0:
            action_indices = action_indices.unsqueeze(0)
        action_indices = action_indices.to(z_t.device, dtype=torch.long).view(-1, 1)
        return self.action_log_probs(z_t).gather(-1, action_indices).squeeze(-1)

    def top_k_actions(
        self,
        z_t: torch.Tensor,
        k: int = 3,
    ) -> Union[List[ViewAction], List[List[ViewAction]]]:
        if z_t.dim() == 1:
            z_t = z_t.unsqueeze(0)
        with torch.no_grad():
            logits = self.forward_joint_logits(z_t)
            top_indices = torch.topk(logits, k=min(k, self.num_actions), dim=-1).indices

        batch_actions: List[List[ViewAction]] = []
        for row in top_indices.cpu().tolist():
            batch_actions.append([get_action_by_index(int(i)) for i in row])
        if len(batch_actions) == 1:
            return batch_actions[0]
        return batch_actions

    def predict(
        self,
        z_t: torch.Tensor,
        active_entity: Optional[str] = None,
        greedy: bool = True,
    ) -> ViewAction:
        if z_t.dim() == 1:
            z_t = z_t.unsqueeze(0)

        with torch.no_grad():
            logits_action = self.forward_joint_logits(z_t)
            if greedy:
                action_idx = logits_action.argmax(dim=-1).item()
            else:
                action_idx = torch.multinomial(torch.softmax(logits_action.squeeze(0), dim=-1), 1).item()

        action = get_action_by_index(int(action_idx))
        if active_entity is None:
            return action
        return ViewAction(
            view_type=action.view_type,
            scope=ViewScope(
                time_window=action.scope.time_window,
                outcome_filter=action.scope.outcome_filter,
                active_entity=active_entity,
            ),
            granularity=action.granularity,
        )

    def predict_batch(
        self,
        z_t: torch.Tensor,
        active_entities: Optional[list] = None,
        greedy: bool = True,
    ) -> list:
        if z_t.dim() == 1:
            z_t = z_t.unsqueeze(0)
        batch_size = z_t.shape[0]
        if active_entities is None:
            active_entities = [None] * batch_size

        with torch.no_grad():
            logits_action = self.forward_joint_logits(z_t)
            if greedy:
                action_indices = logits_action.argmax(dim=-1).tolist()
            else:
                action_probs = torch.softmax(logits_action, dim=-1)
                action_indices = torch.multinomial(action_probs, 1).squeeze(-1).tolist()

        actions = []
        for i in range(batch_size):
            action = get_action_by_index(int(action_indices[i]))
            if active_entities[i] is not None:
                action = ViewAction(
                    view_type=action.view_type,
                    scope=ViewScope(
                        time_window=action.scope.time_window,
                        outcome_filter=action.scope.outcome_filter,
                        active_entity=active_entities[i],
                    ),
                    granularity=action.granularity,
                )
            actions.append(action)
        return actions
