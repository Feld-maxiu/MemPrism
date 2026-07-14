from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
MEMCOMPILER = WORKSPACE / "memcompiler"
for path in (ROOT / "scripts", MEMCOMPILER, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from agent_system.environments.env_package.eb_alfred.grpo_training import (  # noqa: E402
    OfficialAlfredTaskDataset,
)
from train_grpo_planner_eb_alfred import (  # noqa: E402
    TrajectoryRecord,
    WandbLogger,
    _load_worker_records,
    _persist_worker_records,
    _set_worker_thread_env,
    _worker_timeout_reason,
    apply_group_advantages,
    compute_group_advantages,
    empirical_distribution_metrics,
    grpo_loss,
    trajectory_reward,
)


def _trajectory(group_id: int, slot: int, reward: float, error: str = "") -> TrajectoryRecord:
    return TrajectoryRecord(
        trajectory_id=f"g{group_id}s{slot}",
        group_id=group_id,
        group_slot=slot,
        split_index=0,
        task="pick_and_place_simple-X-None-Y-1/trial_1",
        repeat_idx=0,
        instruction="put x on y",
        seed=slot,
        reward=reward,
        error=error,
    )


def test_official_dataset_loads_raw_task_instruction(tmp_path: Path):
    task = "pick_and_place_simple-Mug-None-Desk-1/trial_abc"
    data_root = tmp_path / "json_2.1.0"
    trajectory_dir = data_root / "train" / task
    trajectory_dir.mkdir(parents=True)
    trajectory = {
        "turk_annotations": {
            "anns": [
                {"task_desc": "Put the mug on the desk."},
                {"task_desc": "Move a cup to the table."},
            ]
        }
    }
    (trajectory_dir / "traj_data.json").write_text(json.dumps(trajectory))
    split_file = tmp_path / "oct21.json"
    split_file.write_text(json.dumps({"train": [{"task": task, "repeat_idx": 1}]}))

    dataset = OfficialAlfredTaskDataset(data_root, split_file, "train")
    item = dataset.get(0)
    assert len(dataset) == 1
    assert item.repeat_idx == 1
    assert item.instruction == "Move a cup to the table."
    assert item.trajectory_path == trajectory_dir / "traj_data.json"


def test_real_official_train_split_has_21023_annotations():
    alfred_root = WORKSPACE / "alfred"
    split_file = alfred_root / "data" / "splits" / "oct21.json"
    data_root = alfred_root / "data" / "json_2.1.0"
    if not split_file.is_file() or not data_root.is_dir():
        pytest.skip("official ALFRED data is not mounted")
    dataset = OfficialAlfredTaskDataset(data_root, split_file, "train")
    assert len(dataset) == 21023
    for index in (0, 100, 21022):
        item = dataset.get(index)
        assert item.instruction
        assert item.trajectory_path.is_file()


def test_success_plus_progress_reward_keeps_success_strictly_preferred():
    best_failure = trajectory_reward(0.0, 1.0, 0.2)
    weakest_success = trajectory_reward(1.0, 0.0, 0.2)
    assert best_failure == pytest.approx(0.2)
    assert weakest_success == pytest.approx(1.0)
    assert weakest_success > best_failure


def test_group_advantages_normalize_mixed_rewards_and_zero_constant_rewards():
    mixed = compute_group_advantages([0.0, 0.2, 1.0, 1.2])
    assert sum(mixed) == pytest.approx(0.0, abs=1e-6)
    assert torch.tensor(mixed).std(unbiased=False).item() == pytest.approx(1.0, rel=1e-5)
    assert compute_group_advantages([0.2] * 16) == [0.0] * 16


def test_invalid_or_incomplete_group_is_not_used_for_update():
    records = [_trajectory(0, slot, float(slot % 2)) for slot in range(16)]
    records[3].error = "worker failed"
    metrics = apply_group_advantages(records, 1e-8, expected_group_size=16)
    assert metrics["train/invalid_groups"] == 1.0
    assert metrics["train/mixed_groups"] == 0.0
    assert all(record.advantage == 0.0 for record in records)


def test_action_distribution_metrics_report_effective_counts():
    metrics = empirical_distribution_metrics([0, 0, 36, 72, 108], "train/actions")
    assert metrics["train/actions/unique_actions"] == 4.0
    assert 1.0 < metrics["train/actions/joint_effective_actions"] <= 4.0
    assert metrics["train/actions/tau_effective"] == pytest.approx(4.0, rel=0.15)
    assert metrics["train/actions/top1_share"] == pytest.approx(0.4)


def test_grpo_loss_uses_same_temperature_for_ratio_and_kl():
    torch.manual_seed(0)
    logits = torch.randn(4, 144, requires_grad=True)
    ref_logits = logits.detach().clone()
    temperatures = torch.ones(4)
    log_probs = torch.log_softmax(logits.detach(), dim=-1)
    actions = torch.tensor([0, 10, 50, 143])
    old_logprobs = log_probs.gather(-1, actions[:, None]).squeeze(-1)
    advantages = torch.tensor([-1.0, -0.5, 0.5, 1.0])
    loss, metrics = grpo_loss(
        logits,
        ref_logits,
        actions,
        old_logprobs,
        advantages,
        temperatures,
        clip_eps=0.2,
        kl_coef=0.2,
        entropy_coef=0.003,
    )
    assert math.isfinite(float(loss.item()))
    assert metrics["ratio_mean"] == pytest.approx(1.0, rel=1e-6)
    assert metrics["reverse_kl_to_ref"] == pytest.approx(0.0, abs=1e-7)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_worker_outputs_are_incrementally_recoverable(tmp_path: Path):
    jobs = [
        {
            "trajectory_id": f"g0s{slot}",
            "group_id": 0,
            "group_slot": slot,
            "split_index": 0,
            "seed": slot,
        }
        for slot in range(2)
    ]
    output = tmp_path / "worker_0_rollouts.pt"
    first = _trajectory(0, 0, 0.0)
    second = _trajectory(0, 1, 1.0)

    _persist_worker_records(
        output,
        jobs,
        worker_id=0,
        rollout_fingerprint="policy-a",
        records=[first],
        complete=False,
    )
    restored, complete = _load_worker_records(
        output, jobs, worker_id=0, rollout_fingerprint="policy-a"
    )
    assert [record.trajectory_id for record in restored] == ["g0s0"]
    assert complete is False

    _persist_worker_records(
        output,
        jobs,
        worker_id=0,
        rollout_fingerprint="policy-a",
        records=[first, second],
        complete=True,
    )
    restored, complete = _load_worker_records(
        output, jobs, worker_id=0, rollout_fingerprint="policy-a"
    )
    assert [record.trajectory_id for record in restored] == ["g0s0", "g0s1"]
    assert complete is True

    restored, complete = _load_worker_records(
        output, jobs, worker_id=0, rollout_fingerprint="policy-b"
    )
    assert restored == []
    assert complete is False


def test_worker_timeout_uses_progress_and_optional_hard_limit():
    assert _worker_timeout_reason(
        now=1000.0,
        started_at=0.0,
        last_progress_at=999.0,
        hard_timeout_seconds=0.0,
        stall_timeout_seconds=100.0,
        completed=3,
        total=16,
    ) == ""
    assert "stalled" in _worker_timeout_reason(
        now=1000.0,
        started_at=0.0,
        last_progress_at=899.0,
        hard_timeout_seconds=0.0,
        stall_timeout_seconds=100.0,
        completed=3,
        total=16,
    )
    assert "timed out" in _worker_timeout_reason(
        now=1000.0,
        started_at=0.0,
        last_progress_at=999.0,
        hard_timeout_seconds=900.0,
        stall_timeout_seconds=100.0,
        completed=3,
        total=16,
    )


def test_worker_thread_env_overrides_cpu_library_defaults():
    env = {
        "OMP_NUM_THREADS": "96",
        "MKL_NUM_THREADS": "96",
        "OPENBLAS_NUM_THREADS": "32",
        "UNCHANGED": "yes",
    }
    _set_worker_thread_env(env, 1)
    assert env == {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "UNCHANGED": "yes",
    }
    with pytest.raises(ValueError, match="positive"):
        _set_worker_thread_env(env, 0)


def test_wandb_finish_propagates_failure_exit_code():
    class FakeRun:
        exit_code = None

        def finish(self, *, exit_code: int):
            self.exit_code = exit_code

    logger = WandbLogger.__new__(WandbLogger)
    logger.run = FakeRun()
    logger.finish(exit_code=1)
    assert logger.run.exit_code == 1


def test_wandb_logging_uses_custom_iteration_and_rollout_heartbeat():
    class FakeRun:
        def __init__(self):
            self.payloads = []

        def log(self, payload):
            self.payloads.append(payload)

    logger = WandbLogger.__new__(WandbLogger)
    logger.run = FakeRun()
    logger.log({"train/reward": 0.5}, step=7)
    logger.log_rollout_progress(
        iteration=8,
        completed=32,
        total=128,
        active_workers=8,
    )

    assert logger.run.payloads[0] == {
        "train/reward": 0.5,
        "iteration": 7.0,
    }
    heartbeat = logger.run.payloads[1]
    assert heartbeat["iteration"] == 8.0
    assert heartbeat["rollout/completed"] == 32.0
    assert heartbeat["rollout/fraction"] == pytest.approx(0.25)
    assert heartbeat["rollout/active_workers"] == 8.0
