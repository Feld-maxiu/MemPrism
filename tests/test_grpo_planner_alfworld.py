from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from scripts.train_grpo_planner_alfworld import (
    TrajectoryRecord,
    action_distribution_metrics,
    compute_group_advantages,
    load_optimizer_state_from_checkpoint,
    resolve_policy_checkpoint_paths,
    resolve_start_iteration,
    grpo_loss,
    parse_task_policy_action,
    rollout_summary_metrics,
    select_mixed_reward_groups,
    set_trainable_parameters,
    wait_for_model_ready,
)
from scripts.train_memcompiler_view_planner import ViewPolicyModel
from scripts.train_memcompiler_view_planner import save_checkpoint
from scripts.evaluate_memcompiler_planner_alfworld import load_policy_model

Image = pytest.importorskip("PIL.Image")


class FakePolicyClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def chat(self, messages, temperature=0.0, max_tokens=256):
        self.calls += 1
        if self.responses:
            return self.responses.pop(0)
        return {}


def _policy_args(**overrides):
    values = {
        "mock": False,
        "vlm_image_max_side": 32,
        "task_temperature": 0.0,
        "max_new_tokens": 256,
        "policy_api_retries": 2,
        "policy_retry_sleep": 0.0,
        "policy_invalid_action_retries": 2,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _chat_response(text, prompt_tokens=None):
    response = {"choices": [{"message": {"content": text}}]}
    if prompt_tokens is not None:
        response["usage"] = {"prompt_tokens": prompt_tokens}
    return response


def _shell_default(script_text: str, name: str) -> str:
    match = re.search(rf'{name}="\$\{{{name}:-([^}}]+)\}}"', script_text)
    assert match, f"missing default for {name}"
    return match.group(1)


def _traj(group_id: int, group_slot: int, reward: float) -> TrajectoryRecord:
    return TrajectoryRecord(
        trajectory_id=f"g{group_id}_{group_slot}",
        group_id=group_id,
        group_slot=group_slot,
        gamefile=f"game_{group_id}",
        task_type="pick_and_place",
        goal="test goal",
        split="train",
        reward=reward,
        won=bool(reward > 0.0),
    )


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


def test_select_mixed_reward_groups_filters_constant_groups_and_caps_target():
    trajectories = [
        _traj(0, 0, 0.0),
        _traj(0, 1, 0.0),
        _traj(1, 0, 0.0),
        _traj(1, 1, 1.0),
        _traj(2, 0, 1.0),
        _traj(2, 1, 1.0),
        _traj(3, 0, 0.0),
        _traj(3, 1, 1.0),
    ]

    selected, metrics = select_mixed_reward_groups(trajectories, group_size=2, target_groups=1)

    assert {traj.group_id for traj in selected} == {1}
    assert metrics["candidate_groups"] == 4.0
    assert metrics["mixed_groups"] == 2.0
    assert metrics["selected_groups"] == 1.0
    assert metrics["skipped_constant_groups"] == 2.0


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


def test_parse_task_policy_action_retries_empty_policy_response():
    image = Image.new("RGB", (4, 4), color="white")
    client = FakePolicyClient([{}, _chat_response("<think>ok</think><action>look</action>")])

    record = parse_task_policy_action(_policy_args(), client, "prompt", image, ["look", "inventory"])

    assert client.calls == 2
    assert record["action"] == "look"
    assert record["parse_failed"] is False
    assert record["api_failed"] is False
    assert record["policy_api_retry_count"] == 1


def test_parse_task_policy_action_retries_invalid_action_like_eval_script():
    image = Image.new("RGB", (4, 4), color="white")
    client = FakePolicyClient([
        _chat_response("<think>try object</think><action>take apple</action>", prompt_tokens=100),
        _chat_response("<think>fixed</think><action>look</action>", prompt_tokens=999),
    ])

    record = parse_task_policy_action(_policy_args(), client, "prompt", image, ["look"])

    assert client.calls == 2
    assert record["action"] == "look"
    assert record["raw_action"] == "look"
    assert record["snapped"] is False
    assert record["parse_failed"] is False
    assert record["invalid_action_retry_count"] == 1
    assert record["policy_prompt_tokens"] == 100
    assert record["policy_prompt_token_calls"] == 1


def test_rollout_summary_metrics_reports_initial_policy_prompt_tokens_only():
    traj = _traj(0, 0, 1.0)
    traj.public_steps = [
        {"policy_prompt_tokens": 100, "policy_prompt_token_calls": 1},
        {"policy_prompt_tokens": 150, "policy_prompt_token_calls": 1},
        {"policy_prompt_tokens": None, "policy_prompt_token_calls": None},
    ]

    metrics = rollout_summary_metrics([traj], "val")

    assert metrics["val/policy_prompt_tokens_total"] == pytest.approx(250.0)
    assert metrics["val/policy_prompt_tokens_step_count"] == 2
    assert metrics["val/policy_prompt_tokens_per_step_mean"] == pytest.approx(125.0)
    assert metrics["val/policy_prompt_tokens_per_call_mean"] == pytest.approx(125.0)


def test_wait_for_model_ready_resolves_single_available_model_id():
    class FakeModelClient:
        api_base = "http://localhost:8000/v1"

        def __init__(self):
            self.model_name = "configured-id"
            self.calls = 0

        def list_models(self):
            self.calls += 1
            if self.calls == 1:
                return []
            return ["served-id"]

    client = FakeModelClient()

    wait_for_model_ready(client, "main", timeout_sec=1.0, interval_sec=0.0)

    assert client.calls == 2
    assert client.model_name == "served-id"


def test_grpo_launcher_default_policy_tp_matches_qwen25_vl_attention_heads():
    script = Path("scripts/run_grpo_planner_alfworld.sh").read_text(encoding="utf-8")

    phi_gpus = _shell_default(script, "PHI_GPUS").split(",")
    phi_tp = int(_shell_default(script, "PHI_TP"))
    policy_gpus = _shell_default(script, "POLICY_GPUS").split(",")
    policy_tp = int(_shell_default(script, "POLICY_TP"))

    assert len(phi_gpus) == phi_tp
    assert len(policy_gpus) == policy_tp
    assert 28 % policy_tp == 0


def test_grpo_launcher_defaults_to_planner_kl02_g16_experiment():
    script = Path("scripts/run_grpo_planner_alfworld.sh").read_text(encoding="utf-8")

    assert _shell_default(script, "ITERATIONS") == "100"
    assert _shell_default(script, "SAMPLES_PER_ITERATION") == "8"
    assert _shell_default(script, "GROUP_SIZE") == "16"
    assert _shell_default(script, "API_CONCURRENCY") == "16"
    assert _shell_default(script, "TRAIN_DEVICE") == "cuda:3"
    assert _shell_default(script, "TRAIN_MODE") == "planner"
    assert _shell_default(script, "LR") == "3e-6"
    assert _shell_default(script, "KL_COEF") == "0.2"
    assert _shell_default(script, "ENTROPY_COEF") == "0.003"
    assert _shell_default(script, "UPDATE_EPOCHS") == "1"
    assert _shell_default(script, "VAL_EVERY") == "5"
    assert _shell_default(script, "VAL_GAMES") == "140"
    assert _shell_default(script, "DYNAMIC_GROUP_FILTER") == "0"
    assert "--dynamic-group-filter" in script


def test_resume_checkpoint_uses_d1_as_default_reference():
    args = argparse.Namespace(
        init_checkpoint=Path("checkpoints/d1.pt"),
        resume_checkpoint=Path("checkpoints/grpo_iter_24.pt"),
        ref_checkpoint=None,
    )

    model_path, ref_path = resolve_policy_checkpoint_paths(args)

    assert model_path == Path("checkpoints/grpo_iter_24.pt")
    assert ref_path == Path("checkpoints/d1.pt")


def test_resume_start_iteration_comes_from_checkpoint_epoch():
    checkpoint_dir = Path("logs") / "test_grpo_resume"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"grpo_iter_epoch_{os.getpid()}.pt"
    try:
        torch.save({"epoch": 24}, checkpoint_path)
        args = argparse.Namespace(resume_checkpoint=checkpoint_path, start_iteration=None)

        assert resolve_start_iteration(args) == 25

        args.start_iteration = 30
        assert resolve_start_iteration(args) == 30
    finally:
        if checkpoint_path.exists():
            checkpoint_path.unlink()


def test_resume_optimizer_state_restores_saved_lr():
    args = argparse.Namespace(
        d_model=64,
        obs_dim=384,
        goal_dim=384,
        n_heads=4,
        n_layers=1,
        d_feedforward=128,
        dropout=0.1,
    )
    checkpoint_dir = Path("logs") / "test_grpo_resume"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"grpo_iter_optimizer_{os.getpid()}.pt"
    model = ViewPolicyModel(d_model=64, n_heads=4, n_layers=1, d_feedforward=128)
    trainable = set_trainable_parameters(model, "head")
    optimizer = torch.optim.AdamW([param for _, param in trainable], lr=1e-4)
    try:
        save_checkpoint(checkpoint_path, model, optimizer, args, "grpo", 24, {"train/success": 0.5})

        resumed_model = ViewPolicyModel(d_model=64, n_heads=4, n_layers=1, d_feedforward=128)
        resumed_trainable = set_trainable_parameters(resumed_model, "head")
        resumed_optimizer = torch.optim.AdamW([param for _, param in resumed_trainable], lr=1e-5)

        assert load_optimizer_state_from_checkpoint(resumed_optimizer, checkpoint_path)
        assert resumed_optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
    finally:
        if checkpoint_path.exists():
            checkpoint_path.unlink()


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
