from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
MEMCOMPILER = WORKSPACE / "memcompiler"
for path in (ROOT / "scripts", MEMCOMPILER, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.train_memcompiler_view_planner import ViewPolicyModel  # noqa: E402
from train_grpo_planner_eb_alfred import (  # noqa: E402
    TrajectoryRecord,
    grpo_loss,
    pack_policy_trajectories,
    update_model_from_rollouts,
)


class DisabledScaler:
    def is_enabled(self) -> bool:
        return False


def make_record(slot: int, advantage: float, length: int) -> TrajectoryRecord:
    return TrajectoryRecord(
        trajectory_id=f"trajectory-{slot}",
        group_id=0,
        group_slot=slot,
        split_index=0,
        task="pick_and_place_simple-X-None-Y-1/trial_1",
        repeat_idx=0,
        instruction="put x on y",
        seed=slot,
        advantage=advantage,
        policy_steps=[{} for _ in range(length)],
    )


def test_trajectory_reduction_is_invariant_to_step_duplication():
    torch.manual_seed(0)
    short_logits = torch.randn(2, 144, requires_grad=True)
    actions = torch.tensor([3, 17])
    old_logprobs = torch.log_softmax(short_logits.detach(), dim=-1).gather(
        -1, actions[:, None]
    ).squeeze(-1)
    advantages = torch.tensor([0.5, 2.0])
    loss_short, metrics_short = grpo_loss(
        short_logits,
        short_logits.detach().clone(),
        actions,
        old_logprobs,
        advantages,
        torch.ones(2),
        clip_eps=0.2,
        kl_coef=0.0,
        entropy_coef=0.0,
        trajectory_indices=torch.tensor([0, 1]),
    )

    repeats = 30
    long_logits = torch.cat(
        [short_logits.detach()[0:1], short_logits.detach()[1:2].repeat(repeats, 1)]
    ).requires_grad_()
    long_actions = torch.cat([actions[0:1], actions[1:2].repeat(repeats)])
    long_old_logprobs = torch.cat(
        [old_logprobs[0:1], old_logprobs[1:2].repeat(repeats)]
    )
    long_advantages = torch.cat(
        [advantages[0:1], advantages[1:2].repeat(repeats)]
    )
    loss_long, metrics_long = grpo_loss(
        long_logits,
        long_logits.detach().clone(),
        long_actions,
        long_old_logprobs,
        long_advantages,
        torch.ones(1 + repeats),
        clip_eps=0.2,
        kl_coef=0.0,
        entropy_coef=0.0,
        trajectory_indices=torch.tensor([0] + [1] * repeats),
    )

    assert loss_long.item() == pytest.approx(loss_short.item(), abs=1e-7)
    assert metrics_long["policy_loss"] == pytest.approx(
        metrics_short["policy_loss"], abs=1e-7
    )
    assert metrics_long["ratio_mean"] == pytest.approx(1.0, abs=1e-7)


def test_policy_trajectory_packing_never_splits_a_trajectory():
    records = [make_record(0, -1.0, 2), make_record(1, 0.0, 6), make_record(2, 1.0, 1)]
    packs = pack_policy_trajectories(records, max_steps=4)
    assert [[record.trajectory_id for record in pack] for pack in packs] == [
        ["trajectory-0"],
        ["trajectory-1"],
        ["trajectory-2"],
    ]
    assert sum(len(pack) for pack in packs) == len(records)


def test_update_matches_rollout_eval_mode_and_keeps_trajectories_equal():
    torch.manual_seed(7)
    model = ViewPolicyModel(
        d_model=32,
        obs_dim=4,
        goal_dim=4,
        n_heads=4,
        n_layers=1,
        d_feedforward=64,
        dropout=0.5,
    )
    ref_model = copy.deepcopy(model)
    model.eval()
    ref_model.eval()

    records = [make_record(0, -1.0, 1), make_record(1, 1.0, 3)]
    for record in records:
        for step_index, step in enumerate(record.policy_steps):
            generator = torch.Generator().manual_seed(1000 + record.group_slot * 10 + step_index)
            features = {
                "obs_embed": torch.randn(4, generator=generator),
                "goal_embed": torch.randn(4, generator=generator),
                "window_summary": torch.randn(128, generator=generator),
                "global_stats": torch.randn(8, generator=generator),
            }
            action = record.group_slot
            with torch.no_grad():
                logits = model({key: value.unsqueeze(0) for key, value in features.items()})
                old_logprob = torch.log_softmax(logits, dim=-1)[0, action]
            step.update(
                {
                    "features": features,
                    "action_idx": action,
                    "old_logprob": float(old_logprob.item()),
                    "temperature": 1.0,
                }
            )

    before = [parameter.detach().clone() for parameter in model.parameters()]
    trainable = list(model.parameters())
    optimizer = torch.optim.SGD(trainable, lr=1e-3)
    args = SimpleNamespace(
        advantage_eps=1e-8,
        update_epochs=1,
        update_batch_size=2,
        amp="none",
        clip_eps=0.2,
        kl_coef=0.2,
        entropy_coef=0.0,
        max_grad_norm=1.0,
    )
    metrics = update_model_from_rollouts(
        model,
        ref_model,
        records,
        optimizer,
        DisabledScaler(),
        trainable,
        torch.device("cpu"),
        args,
    )

    assert not model.training
    assert metrics["update/performed"] == 1.0
    assert metrics["update/optimizer_steps"] == 1.0
    assert metrics["update/trajectories"] == 2.0
    assert metrics["update/steps"] == 4.0
    assert metrics["update/reverse_kl_to_ref"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["update/ratio_mean"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["update/clip_fraction"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["update/trajectory_weighted_advantage_mean"] == pytest.approx(0.0)
    assert metrics["update/step_weighted_advantage_mean"] == pytest.approx(0.5)
    assert any(
        not torch.equal(previous, current.detach())
        for previous, current in zip(before, model.parameters())
    )
    assert math.isfinite(metrics["update/total_loss"])
