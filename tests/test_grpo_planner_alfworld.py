from __future__ import annotations

import argparse
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from scripts.train_grpo_planner_alfworld import (
    action_distribution_metrics,
    compute_group_advantages,
    grpo_loss,
    set_trainable_parameters,
)
from scripts.train_memcompiler_view_planner import ViewPolicyModel
from scripts.train_memcompiler_view_planner import save_checkpoint
from scripts.evaluate_memcompiler_planner_alfworld import load_policy_model


def test_compute_group_advantages_zeroes_constant_rewards():
    rewards = [0.0, 0.0, 0.0, 0.0]

    advantages = compute_group_advantages(rewards, eps=1e-8)

    assert advantages == [0.0, 0.0, 0.0, 0.0]


def test_compute_group_advantages_normalizes_mixed_rewards():
    rewards = [0.0, 1.0, 0.0, 1.0]

    advantages = compute_group_advantages(rewards, eps=1e-8)

    assert pytest.approx(sum(advantages), abs=1e-6) == 0.0
    assert advantages[0] < 0.0
    assert advantages[1] > 0.0


def test_grpo_loss_has_finite_components_and_backward():
    torch.manual_seed(0)
    logits = torch.randn(5, 144, requires_grad=True)
    ref_log_probs = torch.log_softmax(torch.randn(5, 144), dim=-1)
    old_log_probs = torch.log_softmax(logits.detach(), dim=-1)
    actions = torch.tensor([0, 5, 7, 9, 11])
    old_action_logprobs = old_log_probs.gather(-1, actions.view(-1, 1)).squeeze(-1)
    advantages = torch.tensor([-1.0, 0.5, 1.0, 0.0, -0.5])

    loss, metrics = grpo_loss(
        logits=logits,
        action_indices=actions,
        old_logprobs=old_action_logprobs,
        advantages=advantages,
        ref_log_probs=ref_log_probs,
        clip_eps=0.2,
        kl_coef=0.05,
        entropy_coef=0.003,
    )

    assert torch.isfinite(loss)
    assert metrics["entropy"] > 0.0
    assert metrics["kl_to_d1"] >= 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_set_trainable_parameters_head_only_and_encoder_head():
    model = ViewPolicyModel(d_model=64, n_heads=4, n_layers=1, d_feedforward=128)

    trainable = set_trainable_parameters(model, "head")
    names = [name for name, _ in trainable]

    assert names
    assert all(name.startswith("planner.head_action.") for name in names)
    assert all(not param.requires_grad for param in model.encoder.parameters())
    assert all(param.requires_grad for param in model.planner.head_action.parameters())

    trainable = set_trainable_parameters(model, "encoder_head")
    names = [name for name, _ in trainable]

    assert any(name.startswith("encoder.") for name in names)
    assert any(name.startswith("planner.head_action.") for name in names)
    assert all(not param.requires_grad for param in model.planner.shared.parameters())
    assert all(not param.requires_grad for param in model.planner.entity_hint_head.parameters())


def test_action_distribution_metrics_sums_to_one():
    metrics = action_distribution_metrics([0, 1, 1, 143], prefix="train")

    joint_total = sum(value for key, value in metrics.items() if key.startswith("train/view_action/"))
    tau_total = sum(value for key, value in metrics.items() if key.startswith("train/view_tau/"))
    sigma_total = sum(value for key, value in metrics.items() if key.startswith("train/view_sigma/"))
    gamma_total = sum(value for key, value in metrics.items() if key.startswith("train/view_gamma/"))

    assert pytest.approx(joint_total) == 1.0
    assert pytest.approx(tau_total) == 1.0
    assert pytest.approx(sigma_total) == 1.0
    assert pytest.approx(gamma_total) == 1.0


def test_grpo_checkpoint_loads_with_existing_eval_loader():
    model = ViewPolicyModel(d_model=64, n_heads=4, n_layers=1, d_feedforward=128)
    args = argparse.Namespace(
        d_model=64,
        obs_dim=384,
        goal_dim=384,
        n_heads=4,
        n_layers=1,
        d_feedforward=128,
        dropout=0.1,
    )
    checkpoint_dir = Path("logs") / "test_grpo_checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"grpo_iter_{os.getpid()}.pt"

    try:
        save_checkpoint(checkpoint_path, model, None, args, "grpo", 1, {"train/success": 0.5})
        loaded = load_policy_model(checkpoint_path, torch.device("cpu"), args)

        logits = loaded({"z_t": torch.randn(2, 64)})
        assert logits.shape == (2, 144)
    finally:
        if checkpoint_path.exists():
            checkpoint_path.unlink()
