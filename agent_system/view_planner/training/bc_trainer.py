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

"""Behavior cloning and soft-distillation trainers for pi_view."""

from __future__ import annotations

import copy
import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader, Dataset

from agent_system.view_compiler.view_types import ALL_VIEW_ACTIONS, ViewAction


def default_action_cost_prior(num_actions: int = 144) -> torch.Tensor:
    return torch.linspace(0.0, 1.0, num_actions, dtype=torch.float32)


def lightweight_structural_action_costs(event_stream, env_idx: int = 0) -> torch.Tensor:
    raw_events, structured_events = event_stream.get_env_stream(env_idx)
    total_events = max(1, len(raw_events))
    total_deltas = 0
    total_failures = 0
    for se in structured_events:
        if se is None:
            continue
        if getattr(se, "delta_s", None):
            total_deltas += 1
        if getattr(se, "outcome_type", None) is not None and str(getattr(se, "outcome_type")).lower().endswith("exception"):
            total_failures += 1

    costs: List[float] = []
    for action in ALL_VIEW_ACTIONS:
        scope_multiplier = 1.0
        if str(action.scope.time_window).lower() == "all":
            scope_multiplier = 1.0
        elif str(action.scope.time_window).lower() == "k2":
            scope_multiplier = 0.65
        else:
            scope_multiplier = 0.4

        filter_bonus = 0.0 if str(action.scope.outcome_filter).lower() == "all" else -0.1
        granularity_cost = {
            "coarse": 0.35,
            "medium": 0.65,
            "fine": 1.0,
        }[str(action.granularity).lower()]
        view_type_cost = {
            "temporal_trace": 0.55,
            "action_effect": 0.65,
            "entity_state": 0.75,
            "dependency_chain": 0.9,
        }[str(action.view_type).lower()]

        density_bonus = min(total_deltas / total_events, 1.0) * 0.1
        failure_bonus = min(total_failures / total_events, 1.0) * 0.1
        cost = max(0.0, scope_multiplier * granularity_cost * view_type_cost + filter_bonus + density_bonus + failure_bonus)
        costs.append(cost)

    tensor = torch.tensor(costs, dtype=torch.float32)
    max_value = tensor.max().item()
    if max_value > 0:
        tensor = tensor / max_value
    return tensor


def visual_token_action_costs(event_stream, compiler, env_idx: int = 0) -> torch.Tensor:
    costs: List[float] = []
    for action in ALL_VIEW_ACTIONS:
        try:
            cost = float(compiler.estimate_tokens(event_stream, action, env_idx=env_idx))
        except Exception:
            cost = float(action.action_index + 1)
        costs.append(cost)
    tensor = torch.tensor(costs, dtype=torch.float32)
    max_value = tensor.max().item()
    if max_value > 0:
        tensor = tensor / max_value
    return tensor


class ViewPlanningDataset(Dataset):
    def __init__(self, z_vectors: Sequence[torch.Tensor], y_tau: Sequence[int], y_sigma: Sequence[int], y_gamma: Sequence[int]):
        assert len(z_vectors) == len(y_tau) == len(y_sigma) == len(y_gamma)
        self.z_vectors = list(z_vectors)
        self.y_tau = list(y_tau)
        self.y_sigma = list(y_sigma)
        self.y_gamma = list(y_gamma)

    def __len__(self) -> int:
        return len(self.z_vectors)

    def __getitem__(self, idx: int):
        return self.z_vectors[idx], self.y_tau[idx], self.y_sigma[idx], self.y_gamma[idx]


class SoftDistillationDataset(Dataset):
    def __init__(self, z_vectors: Sequence[torch.Tensor], teacher_distributions: Sequence[torch.Tensor], action_costs: Optional[Sequence[torch.Tensor]] = None):
        assert len(z_vectors) == len(teacher_distributions)
        if action_costs is not None:
            assert len(action_costs) == len(z_vectors)
        self.z_vectors = list(z_vectors)
        self.teacher_distributions = list(teacher_distributions)
        self.action_costs = list(action_costs) if action_costs is not None else [torch.zeros(144) for _ in z_vectors]

    def __len__(self) -> int:
        return len(self.z_vectors)

    def __getitem__(self, idx: int):
        return self.z_vectors[idx], self.teacher_distributions[idx], idx, self.action_costs[idx]


class SoftDistillationTrainer:
    def __init__(
        self,
        planner: nn.Module,
        lr: float = 5e-6,
        lambda_cost: float = 0.01,
        weight_decay: float = 0.01,
        device: str = "cpu",
        max_grad_norm: float = 1.0,
        scheduler: Optional[_LRScheduler] = None,
        use_amp: bool = False,
    ):
        self.planner = planner.to(device)
        self.lambda_cost = lambda_cost
        self.device = device
        self.max_grad_norm = max_grad_norm
        self.scheduler = scheduler
        self.use_amp = use_amp and device.startswith("cuda")
        self.scaler = GradScaler(enabled=self.use_amp)
        self.optimizer = AdamW(self.planner.parameters(), lr=lr, weight_decay=weight_decay)

    def step_scheduler(self) -> None:
        if self.scheduler is not None:
            self.scheduler.step()

    def make_reference_planner(self) -> nn.Module:
        ref = copy.deepcopy(self.planner)
        ref.eval()
        for param in ref.parameters():
            param.requires_grad = False
        return ref

    def _move_batch(self, z_t: torch.Tensor, teacher_q: torch.Tensor, action_costs: Optional[torch.Tensor]):
        z_t = z_t.to(self.device)
        teacher_q = teacher_q.to(self.device, dtype=torch.float32)
        if action_costs is None:
            action_costs = torch.zeros(z_t.shape[0], 144, device=self.device)
        else:
            action_costs = action_costs.to(self.device, dtype=torch.float32)
        return z_t, teacher_q, action_costs

    def train_step(self, z_t: torch.Tensor, teacher_q: torch.Tensor, action_costs: Optional[torch.Tensor] = None) -> Dict[str, float]:
        self.planner.train()
        self.optimizer.zero_grad()
        z_t, teacher_q, action_costs = self._move_batch(z_t, teacher_q, action_costs)

        with autocast(enabled=self.use_amp):
            joint_logits = self.planner.forward_joint_logits(z_t)
            log_probs = torch.log_softmax(joint_logits, dim=-1)
            probs = log_probs.exp()
            distillation_kl = F.kl_div(log_probs, teacher_q, reduction="batchmean")
            expected_cost = (probs * action_costs).sum(dim=-1).mean()
            loss = distillation_kl + self.lambda_cost * expected_cost

        if self.use_amp:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.planner.parameters(), self.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.planner.parameters(), self.max_grad_norm)
            self.optimizer.step()

        self.step_scheduler()
        with torch.no_grad():
            teacher_top = teacher_q.argmax(dim=-1)
            pred_top = joint_logits.argmax(dim=-1)
            view_type_accuracy = ((pred_top // 36) == (teacher_top // 36)).float().mean().item()

        return {
            "distillation_kl": distillation_kl.item(),
            "expected_cost": expected_cost.item(),
            "loss": loss.item(),
            "view_type_accuracy": view_type_accuracy,
        }


class BCTrainer:
    def __init__(
        self,
        planner: nn.Module,
        lr: float = 5e-6,
        weight_decay: float = 0.01,
        device: str = "cpu",
        max_grad_norm: float = 1.0,
        scheduler: Optional[_LRScheduler] = None,
        use_amp: bool = False,
    ):
        self.planner = planner.to(device)
        self.device = device
        self.max_grad_norm = max_grad_norm
        self.scheduler = scheduler
        self.use_amp = use_amp and device.startswith("cuda")
        self.scaler = GradScaler(enabled=self.use_amp)
        self.optimizer = AdamW(self.planner.parameters(), lr=lr, weight_decay=weight_decay)

    def _move_batch(
        self,
        z_t: torch.Tensor,
        y_tau: torch.Tensor,
        y_sigma: torch.Tensor,
        y_gamma: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_t = z_t.to(self.device)
        y_tau = y_tau.to(self.device, dtype=torch.long)
        y_sigma = y_sigma.to(self.device, dtype=torch.long)
        y_gamma = y_gamma.to(self.device, dtype=torch.long)
        return z_t, y_tau, y_sigma, y_gamma

    def _move_optimizer_state_to_device(self) -> None:
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(self.device)

    def step_scheduler(self) -> None:
        if self.scheduler is not None:
            self.scheduler.step()

    def _axis_logits(self, z_t: torch.Tensor):
        return self.planner.forward_diagnostics(z_t)

    def train_step(
        self,
        z_t: torch.Tensor,
        y_tau: torch.Tensor,
        y_sigma: torch.Tensor,
        y_gamma: torch.Tensor,
    ) -> Dict[str, float]:
        self.planner.train()
        self.optimizer.zero_grad()

        z_t, y_tau, y_sigma, y_gamma = self._move_batch(z_t, y_tau, y_sigma, y_gamma)

        with autocast(enabled=self.use_amp):
            logits_tau, logits_sigma, logits_gamma, _ = self._axis_logits(z_t)
            loss_tau = F.cross_entropy(logits_tau, y_tau)
            loss_sigma = F.cross_entropy(logits_sigma, y_sigma)
            loss_gamma = F.cross_entropy(logits_gamma, y_gamma)
            loss = loss_tau + loss_sigma + loss_gamma
        if self.use_amp:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.planner.parameters(), self.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.planner.parameters(), self.max_grad_norm)
            self.optimizer.step()

        self.step_scheduler()

        return {
            "loss": loss.item(),
            "loss_tau": loss_tau.item(),
            "loss_sigma": loss_sigma.item(),
            "loss_gamma": loss_gamma.item(),
        }

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        total_loss = 0.0
        total_tau = 0.0
        total_sigma = 0.0
        total_gamma = 0.0
        total_samples = 0

        for z_t, y_tau, y_sigma, y_gamma in dataloader:
            losses = self.train_step(z_t, y_tau, y_sigma, y_gamma)
            n = len(z_t)
            total_loss += losses["loss"] * n
            total_tau += losses["loss_tau"] * n
            total_sigma += losses["loss_sigma"] * n
            total_gamma += losses["loss_gamma"] * n
            total_samples += n

        if total_samples == 0:
            return {"loss": 0.0, "loss_tau": 0.0, "loss_sigma": 0.0, "loss_gamma": 0.0}

        return {
            "loss": total_loss / total_samples,
            "loss_tau": total_tau / total_samples,
            "loss_sigma": total_sigma / total_samples,
            "loss_gamma": total_gamma / total_samples,
        }

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.planner.eval()
        correct_tau = 0
        correct_sigma = 0
        correct_gamma = 0
        total = 0

        with torch.no_grad():
            for z_t, y_tau, y_sigma, y_gamma in dataloader:
                z_t = z_t.to(self.device)
                y_tau = y_tau.to(dtype=torch.long)
                y_sigma = y_sigma.to(dtype=torch.long)
                y_gamma = y_gamma.to(dtype=torch.long)
                logits_tau, logits_sigma, logits_gamma, _ = self._axis_logits(z_t)

                pred_tau = logits_tau.argmax(dim=-1).cpu()
                pred_sigma = logits_sigma.argmax(dim=-1).cpu()
                pred_gamma = logits_gamma.argmax(dim=-1).cpu()

                correct_tau += (pred_tau == y_tau).sum().item()
                correct_sigma += (pred_sigma == y_sigma).sum().item()
                correct_gamma += (pred_gamma == y_gamma).sum().item()
                total += len(z_t)

        if total == 0:
            return {"acc_tau": 0.0, "acc_sigma": 0.0, "acc_gamma": 0.0}

        return {
            "acc_tau": correct_tau / total,
            "acc_sigma": correct_sigma / total,
            "acc_gamma": correct_gamma / total,
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "planner_state_dict": self.planner.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "device": self.device,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        if isinstance(checkpoint, dict) and "planner_state_dict" in checkpoint:
            self.planner.load_state_dict(checkpoint["planner_state_dict"])
            if "optimizer_state_dict" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                self._move_optimizer_state_to_device()
            return

        self.planner.load_state_dict(checkpoint)
