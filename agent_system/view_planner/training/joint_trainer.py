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

"""Step D2/DPO training for pi_view.

The MemPrism Adapter keeps the target VLM frozen and optimizes
only Enc + pi_view.  Preference optimization uses a frozen copy of the
distilled planner as the DPO reference policy and operates over the same
144-way categorical action space as inference.
"""

from __future__ import annotations

import copy
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader, Dataset

from agent_system.view_compiler.view_types import (
    ViewAction,
    encode_granularity,
    encode_scope,
    encode_view_type,
    view_action_from_dict,
)


def factors_to_action_index(
    tau: torch.Tensor,
    window: torch.Tensor,
    outcome: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor:
    """Pack the paper's (tau, window, outcome, gamma) factors."""
    return (
        tau.to(dtype=torch.long) * 36
        + window.to(dtype=torch.long) * 12
        + outcome.to(dtype=torch.long) * 3
        + gamma.to(dtype=torch.long)
    )


def action_index_to_factors(
    indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack joint indices into tau, window, outcome, and gamma labels."""
    indices = indices.to(dtype=torch.long)
    tau = indices // 36
    window = (indices % 36) // 12
    outcome = (indices % 12) // 3
    gamma = indices % 3
    return tau, window, outcome, gamma


def axis_to_action_index(
    tau: torch.Tensor,
    sigma: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor:
    """Pack legacy (tau, combined-scope sigma, gamma) labels."""
    return tau.to(dtype=torch.long) * 36 + sigma.to(dtype=torch.long) * 3 + gamma.to(dtype=torch.long)


def action_index_to_axes(indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack legacy tau, combined-scope sigma, and gamma labels."""
    tau, window, outcome, gamma = action_index_to_factors(indices)
    sigma = window * 4 + outcome
    return tau, sigma, gamma


def _coerce_joint_action_index(action: Any) -> int:
    if isinstance(action, int):
        return action
    if isinstance(action, ViewAction):
        return action.action_index
    if isinstance(action, dict):
        return view_action_from_dict(action).action_index
    raise TypeError(f"Unsupported action index value: {action!r}")


class DPOPairDataset(Dataset):
    """Dataset of Step-D2 pairs using joint 144-way action indices."""

    def __init__(
        self,
        z_vectors: Sequence[torch.Tensor],
        a_plus: Sequence[Any],
        a_minus: Sequence[Any],
        pair_types: Optional[Sequence[str]] = None,
        metadata: Optional[Sequence[Dict[str, Any]]] = None,
    ):
        n = len(z_vectors)
        assert n == len(a_plus) == len(a_minus)
        if pair_types is not None:
            assert n == len(pair_types)
        if metadata is not None:
            assert n == len(metadata)
        self.z_vectors = list(z_vectors)
        self.a_plus = [_coerce_joint_action_index(x) for x in a_plus]
        self.a_minus = [_coerce_joint_action_index(x) for x in a_minus]
        self.pair_types = list(pair_types) if pair_types is not None else ["unknown"] * n
        self.metadata = list(metadata) if metadata is not None else [{} for _ in range(n)]

    def __len__(self) -> int:
        return len(self.z_vectors)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        return self.z_vectors[idx], self.a_plus[idx], self.a_minus[idx]

    @classmethod
    def from_pair_records(cls, records: Sequence[Dict[str, Any]]) -> "DPOPairDataset":
        return cls(
            z_vectors=[record["z_t"] for record in records],
            a_plus=[record["a_plus"] for record in records],
            a_minus=[record["a_minus"] for record in records],
            pair_types=[record.get("pair_type", "unknown") for record in records],
            metadata=[record.get("metadata", {}) for record in records],
        )


class PreferenceDataset(Dataset):
    """Backward-compatible axis-label preference dataset.

    New code should prefer ``DPOPairDataset``.  This class remains so older
    training scripts/tests can pass axis labels and still train the joint
    categorical planner.
    """

    def __init__(
        self,
        z_vectors: List[torch.Tensor],
        pref_tau: List[int],
        pref_sigma: List[int],
        pref_gamma: List[int],
        dispr_tau: List[int],
        dispr_sigma: List[int],
        dispr_gamma: List[int],
        costs: Optional[List[float]] = None,
    ):
        n = len(z_vectors)
        assert n == len(pref_tau) == len(pref_sigma) == len(pref_gamma)
        assert n == len(dispr_tau) == len(dispr_sigma) == len(dispr_gamma)
        if costs is not None:
            assert n == len(costs)
        self.z_vectors = z_vectors
        self.pref_tau = pref_tau
        self.pref_sigma = pref_sigma
        self.pref_gamma = pref_gamma
        self.dispr_tau = dispr_tau
        self.dispr_sigma = dispr_sigma
        self.dispr_gamma = dispr_gamma
        self.costs = costs

    def __len__(self) -> int:
        return len(self.z_vectors)

    def __getitem__(
        self, idx: int,
    ) -> Tuple[torch.Tensor, int, int, int, int, int, int, float]:
        cost = self.costs[idx] if self.costs is not None else 0.0
        return (
            self.z_vectors[idx],
            self.pref_tau[idx],
            self.pref_sigma[idx],
            self.pref_gamma[idx],
            self.dispr_tau[idx],
            self.dispr_sigma[idx],
            self.dispr_gamma[idx],
            cost,
        )

    @classmethod
    def from_ranked_candidates(
        cls,
        z_vectors: List[torch.Tensor],
        candidate_lists: List[List[ViewAction]],
        utility_lists: List[List[float]],
        costs: Optional[List[float]] = None,
    ) -> "PreferenceDataset":
        assert len(z_vectors) == len(candidate_lists) == len(utility_lists)

        pref_tau: List[int] = []
        pref_sigma: List[int] = []
        pref_gamma: List[int] = []
        dispr_tau: List[int] = []
        dispr_sigma: List[int] = []
        dispr_gamma: List[int] = []

        for candidates, utilities in zip(candidate_lists, utility_lists):
            assert len(candidates) == len(utilities)
            if not candidates:
                raise ValueError("candidate lists must be non-empty")

            ranked = sorted(range(len(utilities)), key=lambda i: (utilities[i], -i))
            dispreferred = candidates[ranked[0]]
            preferred = candidates[ranked[-1]]

            pref_tau.append(encode_view_type(preferred.view_type))
            pref_sigma.append(encode_scope(preferred.scope))
            pref_gamma.append(encode_granularity(preferred.granularity))
            dispr_tau.append(encode_view_type(dispreferred.view_type))
            dispr_sigma.append(encode_scope(dispreferred.scope))
            dispr_gamma.append(encode_granularity(dispreferred.granularity))

        return cls(
            z_vectors,
            pref_tau,
            pref_sigma,
            pref_gamma,
            dispr_tau,
            dispr_sigma,
            dispr_gamma,
            costs,
        )


class DPOTrainer:
    """Standard DPO trainer over joint 144-way action indices."""

    def __init__(
        self,
        planner: nn.Module,
        ref_planner: Optional[nn.Module] = None,
        beta: float = 0.1,
        alpha: float = 0.02,
        lr: float = 5e-6,
        weight_decay: float = 0.01,
        device: str = "cpu",
        max_grad_norm: float = 1.0,
        scheduler: Optional[_LRScheduler] = None,
        use_amp: bool = False,
    ):
        self.planner = planner.to(device)
        reference_source = ref_planner if ref_planner is not None else planner
        self.ref_planner = copy.deepcopy(reference_source).to(device)
        self.ref_planner.eval()
        for param in self.ref_planner.parameters():
            param.requires_grad = False

        self.beta = beta
        self.alpha = alpha
        self.device = device
        self.max_grad_norm = max_grad_norm
        self.scheduler = scheduler
        self.use_amp = use_amp and device.startswith("cuda")
        self.scaler = GradScaler(enabled=self.use_amp)

        self.optimizer = AdamW(
            self.planner.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

    def _move_optimizer_state_to_device(self) -> None:
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(self.device)

    def step_scheduler(self) -> None:
        if self.scheduler is not None:
            self.scheduler.step()

    def _move_joint_batch(
        self,
        z_t: torch.Tensor,
        plus_idx: torch.Tensor,
        minus_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not torch.is_tensor(plus_idx):
            plus_idx = torch.as_tensor(plus_idx)
        if not torch.is_tensor(minus_idx):
            minus_idx = torch.as_tensor(minus_idx)
        return (
            z_t.to(self.device),
            plus_idx.to(self.device, dtype=torch.long),
            minus_idx.to(self.device, dtype=torch.long),
        )

    def dpo_loss_from_indices(
        self,
        z_t: torch.Tensor,
        plus_idx: torch.Tensor,
        minus_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute -log sigmoid(beta * delta) + alpha KL(pi_ref || pi_theta)."""
        theta_log_probs = self.planner.action_log_probs(z_t)
        logp_theta_plus = theta_log_probs.gather(-1, plus_idx.view(-1, 1)).squeeze(-1)
        logp_theta_minus = theta_log_probs.gather(-1, minus_idx.view(-1, 1)).squeeze(-1)

        with torch.no_grad():
            ref_log_probs = self.ref_planner.action_log_probs(z_t)
            logp_ref_plus = ref_log_probs.gather(-1, plus_idx.view(-1, 1)).squeeze(-1)
            logp_ref_minus = ref_log_probs.gather(-1, minus_idx.view(-1, 1)).squeeze(-1)

        delta = (logp_theta_plus - logp_ref_plus) - (logp_theta_minus - logp_ref_minus)
        dpo_loss = -F.logsigmoid(self.beta * delta).mean()

        ref_probs = ref_log_probs.exp()
        kl_to_ref = (ref_probs * (ref_log_probs - theta_log_probs)).sum(dim=-1).mean()
        loss = dpo_loss + self.alpha * kl_to_ref

        with torch.no_grad():
            pred_idx = theta_log_probs.argmax(dim=-1)
            plus_tau, plus_sigma, plus_gamma = action_index_to_axes(plus_idx)
            pred_tau, pred_sigma, pred_gamma = action_index_to_axes(pred_idx)

        return loss, {
            "dpo_loss": dpo_loss.item(),
            "kl_to_ref": kl_to_ref.item(),
            "kl_approx": kl_to_ref.item(),
            "total_loss": loss.item(),
            "logp_pref_mean": logp_theta_plus.mean().item(),
            "logp_dispr_mean": logp_theta_minus.mean().item(),
            "pref_acc_tau": (pred_tau == plus_tau).float().mean().item(),
            "pref_acc_sigma": (pred_sigma == plus_sigma).float().mean().item(),
            "pref_acc_gamma": (pred_gamma == plus_gamma).float().mean().item(),
        }

    def train_step(
        self,
        z_t: torch.Tensor,
        plus_idx: torch.Tensor,
        minus_idx: torch.Tensor,
    ) -> Dict[str, float]:
        self.planner.train()
        self.optimizer.zero_grad()
        z_t, plus_idx, minus_idx = self._move_joint_batch(z_t, plus_idx, minus_idx)

        with autocast(enabled=self.use_amp):
            loss, metrics = self.dpo_loss_from_indices(z_t, plus_idx, minus_idx)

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
        return metrics

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        accum: Dict[str, float] = {}
        total_samples = 0
        for z_t, plus_idx, minus_idx in dataloader:
            metrics = self.train_step(z_t, plus_idx, minus_idx)
            n = len(z_t)
            for key, value in metrics.items():
                accum[key] = accum.get(key, 0.0) + value * n
            total_samples += n
        if total_samples == 0:
            return {}
        return {key: value / total_samples for key, value in accum.items()}

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.planner.eval()
        accum: Dict[str, float] = {}
        total_samples = 0
        with torch.no_grad():
            for z_t, plus_idx, minus_idx in dataloader:
                z_t, plus_idx, minus_idx = self._move_joint_batch(z_t, plus_idx, minus_idx)
                _, metrics = self.dpo_loss_from_indices(z_t, plus_idx, minus_idx)
                n = len(z_t)
                for key, value in metrics.items():
                    accum[key] = accum.get(key, 0.0) + value * n
                total_samples += n
        if total_samples == 0:
            return {}
        return {key: value / total_samples for key, value in accum.items()}

    def save(self, path: str, epoch: int = 0, metrics: Optional[Dict[str, float]] = None) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        checkpoint = {
            "planner_state_dict": self.planner.state_dict(),
            "ref_planner_state_dict": self.ref_planner.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "device": self.device,
            "epoch": epoch,
        }
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        if metrics is not None:
            checkpoint["metrics"] = metrics
        torch.save(checkpoint, path)

    def load(self, path: str) -> Dict[str, Any]:
        checkpoint = torch.load(path, map_location=self.device)
        if isinstance(checkpoint, dict) and "planner_state_dict" in checkpoint:
            self.planner.load_state_dict(checkpoint["planner_state_dict"])
            if "ref_planner_state_dict" in checkpoint:
                self.ref_planner.load_state_dict(checkpoint["ref_planner_state_dict"])
            if "optimizer_state_dict" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                self._move_optimizer_state_to_device()
            if "scheduler_state_dict" in checkpoint and self.scheduler is not None:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            return {
                "epoch": checkpoint.get("epoch", 0),
                "metrics": checkpoint.get("metrics", None),
            }
        self.planner.load_state_dict(checkpoint)
        return {"epoch": 0, "metrics": None}


class JointTrainer(DPOTrainer):
    """Backward-compatible DPO trainer accepting three-axis labels."""

    def __init__(
        self,
        planner: nn.Module,
        ref_planner: Optional[nn.Module] = None,
        lambda_bc: float = 0.1,
        lambda_cost: float = 0.01,
        beta: float = 0.1,
        alpha: Optional[float] = None,
        lr: float = 5e-6,
        weight_decay: float = 0.01,
        device: str = "cpu",
        max_grad_norm: float = 1.0,
        scheduler: Optional[_LRScheduler] = None,
        use_amp: bool = False,
        cost_fn: Optional[Callable] = None,
    ):
        if ref_planner is not None and not isinstance(ref_planner, nn.Module):
            lambda_bc = float(ref_planner)
            ref_planner = None
        anchor_alpha = lambda_bc if alpha is None else alpha
        super().__init__(
            planner=planner,
            ref_planner=ref_planner,
            beta=beta,
            alpha=anchor_alpha,
            lr=lr,
            weight_decay=weight_decay,
            device=device,
            max_grad_norm=max_grad_norm,
            scheduler=scheduler,
            use_amp=use_amp,
        )
        self.lambda_bc = anchor_alpha
        self.lambda_cost = lambda_cost
        self.cost_fn = cost_fn

    def _move_axis_batch(
        self,
        z_t: torch.Tensor,
        pref_tau: torch.Tensor,
        pref_sigma: torch.Tensor,
        pref_gamma: torch.Tensor,
        dispr_tau: torch.Tensor,
        dispr_sigma: torch.Tensor,
        dispr_gamma: torch.Tensor,
        costs: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if not torch.is_tensor(pref_tau):
            pref_tau = torch.as_tensor(pref_tau)
        if not torch.is_tensor(pref_sigma):
            pref_sigma = torch.as_tensor(pref_sigma)
        if not torch.is_tensor(pref_gamma):
            pref_gamma = torch.as_tensor(pref_gamma)
        if not torch.is_tensor(dispr_tau):
            dispr_tau = torch.as_tensor(dispr_tau)
        if not torch.is_tensor(dispr_sigma):
            dispr_sigma = torch.as_tensor(dispr_sigma)
        if not torch.is_tensor(dispr_gamma):
            dispr_gamma = torch.as_tensor(dispr_gamma)
        z_t = z_t.to(self.device)
        pref_tau = pref_tau.to(self.device, dtype=torch.long)
        pref_sigma = pref_sigma.to(self.device, dtype=torch.long)
        pref_gamma = pref_gamma.to(self.device, dtype=torch.long)
        dispr_tau = dispr_tau.to(self.device, dtype=torch.long)
        dispr_sigma = dispr_sigma.to(self.device, dtype=torch.long)
        dispr_gamma = dispr_gamma.to(self.device, dtype=torch.long)
        if costs is not None:
            costs = costs.to(self.device, dtype=torch.float32)
        return z_t, pref_tau, pref_sigma, pref_gamma, dispr_tau, dispr_sigma, dispr_gamma, costs

    def dpo_loss(
        self,
        z_t: torch.Tensor,
        preferred_tau: torch.Tensor,
        preferred_sigma: torch.Tensor,
        preferred_gamma: torch.Tensor,
        dispreferred_tau: torch.Tensor,
        dispreferred_sigma: torch.Tensor,
        dispreferred_gamma: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        plus_idx = axis_to_action_index(preferred_tau, preferred_sigma, preferred_gamma)
        minus_idx = axis_to_action_index(dispreferred_tau, dispreferred_sigma, dispreferred_gamma)
        loss, metrics = self.dpo_loss_from_indices(z_t, plus_idx, minus_idx)
        metrics["bc_loss"] = metrics["kl_to_ref"]
        return loss, metrics

    def train_step(
        self,
        z_t: torch.Tensor,
        pref_tau: torch.Tensor,
        pref_sigma: torch.Tensor,
        pref_gamma: torch.Tensor,
        dispr_tau: torch.Tensor,
        dispr_sigma: torch.Tensor,
        dispr_gamma: torch.Tensor,
        costs: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        self.planner.train()
        self.optimizer.zero_grad()
        z_t, pref_tau, pref_sigma, pref_gamma, dispr_tau, dispr_sigma, dispr_gamma, costs = self._move_axis_batch(
            z_t, pref_tau, pref_sigma, pref_gamma, dispr_tau, dispr_sigma, dispr_gamma, costs,
        )

        with autocast(enabled=self.use_amp):
            loss, metrics = self.dpo_loss(
                z_t,
                pref_tau, pref_sigma, pref_gamma,
                dispr_tau, dispr_sigma, dispr_gamma,
            )
            if costs is not None and costs.numel() > 0 and costs.sum().item() != 0.0:
                cost_penalty = self.lambda_cost * costs.mean()
                loss = loss + cost_penalty
                metrics["cost_penalty"] = cost_penalty.item()
            elif self.cost_fn is not None:
                with torch.no_grad():
                    cost_values = self.cost_fn(pref_tau, pref_sigma, pref_gamma)
                cost_penalty = self.lambda_cost * cost_values.mean()
                loss = loss + cost_penalty
                metrics["cost_penalty"] = cost_penalty.item()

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
        return metrics

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        accum: Dict[str, float] = {}
        total_samples = 0
        for batch in dataloader:
            z_t = batch[0]
            pref_tau, pref_sigma, pref_gamma = batch[1], batch[2], batch[3]
            dispr_tau, dispr_sigma, dispr_gamma = batch[4], batch[5], batch[6]
            costs = batch[7] if len(batch) > 7 else None
            metrics = self.train_step(
                z_t,
                pref_tau, pref_sigma, pref_gamma,
                dispr_tau, dispr_sigma, dispr_gamma,
                costs,
            )
            n = len(z_t)
            for key, value in metrics.items():
                accum[key] = accum.get(key, 0.0) + value * n
            total_samples += n
        if total_samples == 0:
            return {}
        return {key: value / total_samples for key, value in accum.items()}

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.planner.eval()
        accum: Dict[str, float] = {}
        total_samples = 0
        with torch.no_grad():
            for batch in dataloader:
                z_t = batch[0].to(self.device)
                pref_tau = batch[1].to(self.device, dtype=torch.long)
                pref_sigma = batch[2].to(self.device, dtype=torch.long)
                pref_gamma = batch[3].to(self.device, dtype=torch.long)
                dispr_tau = batch[4].to(self.device, dtype=torch.long)
                dispr_sigma = batch[5].to(self.device, dtype=torch.long)
                dispr_gamma = batch[6].to(self.device, dtype=torch.long)
                _, metrics = self.dpo_loss(
                    z_t,
                    pref_tau, pref_sigma, pref_gamma,
                    dispr_tau, dispr_sigma, dispr_gamma,
                )
                n = len(z_t)
                for key, value in metrics.items():
                    accum[key] = accum.get(key, 0.0) + value * n
                total_samples += n
        if total_samples == 0:
            return {}
        return {key: value / total_samples for key, value in accum.items()}
