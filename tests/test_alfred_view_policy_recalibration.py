from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from recalibrate_alfred_view_policy import (  # noqa: E402
    effective_action_metrics,
    normalized_teacher_mean,
    update_biases,
)


def test_teacher_mean_normalizes_each_record_before_averaging():
    first = torch.zeros(144)
    first[0] = 2.0
    second = torch.zeros(144)
    second[1] = 10.0
    mean = normalized_teacher_mean([{"q_T": first}, {"q_T": second}], 1e-8)
    assert mean.sum().item() == pytest.approx(1.0)
    assert mean[0].item() == pytest.approx(0.5, rel=1e-5)
    assert mean[1].item() == pytest.approx(0.5, rel=1e-5)


def test_bias_update_keeps_model_and_planner_states_consistent():
    checkpoint = {
        "model_state_dict": {"planner.head_action.bias": torch.zeros(144)},
        "planner_state_dict": {"head_action.bias": torch.zeros(144)},
    }
    correction = torch.linspace(-1.0, 1.0, 144, dtype=torch.float64)
    update_biases(checkpoint, correction)
    model_bias = checkpoint["model_state_dict"]["planner.head_action.bias"]
    planner_bias = checkpoint["planner_state_dict"]["head_action.bias"]
    assert torch.equal(model_bias, planner_bias)
    assert torch.allclose(model_bias, correction.to(torch.float32))


def test_effective_action_metrics_identify_uniform_distribution():
    metrics = effective_action_metrics(torch.zeros(8, 144))
    assert metrics["state_effective_actions"] == pytest.approx(144.0, rel=1e-6)
    assert metrics["mean_distribution_effective_actions"] == pytest.approx(
        144.0, rel=1e-6
    )
    assert metrics["argmax_unique_actions"] == 1.0
