"""Focused contracts for the canonical MemPrism API and legacy compatibility."""

from pathlib import Path

import torch
from PIL import ImageChops

from agent_system.event_stream import (
    EventStream,
    OutcomeType,
    RawEvent,
    StateDiff,
    StructuredEvent,
)
from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_compiler.view_types import (
    ALL_VIEW_ACTIONS,
    VIEW_ACTION_SCHEMA_VERSION,
    get_action_space_fingerprint,
    view_action_from_dict,
    view_action_to_dict,
)
from agent_system.view_planner.training.joint_trainer import (
    action_index_to_axes,
    action_index_to_factors,
    axis_to_action_index,
    factors_to_action_index,
)
from memprism import Composer, Render, ViewRouter
from memprism.router import get_action_space_description


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ACTION_FINGERPRINT = (
    "58fcb31c85aa80d8656ee32cfadbf387d1c682e38a18ce59c66005f33483280e"
)


def _stream() -> EventStream:
    stream = EventStream()
    for step in range(4):
        raw = RawEvent(
            o_t=f"observation {step}",
            a_t=f"action {step}",
            y_t=f"result {step}",
            m_t={"step_idx": step},
        )
        event = StructuredEvent(
            time=float(step),
            entity="drawer",
            act_type="open",
            outcome_type=OutcomeType.STATE_UPDATE,
            delta_s=[
                StateDiff(
                    "drawer",
                    new_value="closed" if step == 0 else "open",
                )
            ],
        )
        event.step_idx = step
        event.action_label = raw.a_t
        stream.append(raw, event)
    return stream


def test_canonical_four_factor_action_contract_is_stable():
    assert len(ALL_VIEW_ACTIONS) == 144
    assert get_action_space_fingerprint() == EXPECTED_ACTION_FINGERPRINT
    description = get_action_space_description()
    assert description["schema_version"] == VIEW_ACTION_SCHEMA_VERSION
    assert description["fingerprint"] == EXPECTED_ACTION_FINGERPRINT
    assert "sigma" not in description
    assert description["tau"] == [
        "TemporalTrace",
        "ActionEffect",
        "EntityState",
        "DependencyChain",
    ]

    indices = torch.arange(144)
    tau, window, outcome, gamma = action_index_to_factors(indices)
    assert torch.equal(
        factors_to_action_index(tau, window, outcome, gamma),
        indices,
    )

    legacy_tau, sigma, legacy_gamma = action_index_to_axes(indices)
    assert torch.equal(
        axis_to_action_index(legacy_tau, sigma, legacy_gamma),
        indices,
    )


def test_legacy_action_names_read_and_write_canonically():
    action = view_action_from_dict(
        {
            "tau": "ActionOutcome",
            "window": "recent_short",
            "filter": "failure",
            "gamma": "medium",
        }
    )
    assert view_action_to_dict(action) == {
        "tau": "ActionEffect",
        "window": "recent_short",
        "filter": "exception",
        "gamma": "medium",
    }


def test_memprism_public_path_matches_legacy_rendering_for_all_actions():
    stream = _stream()
    _, structured_events = stream.snapshot(0)
    before = [event.to_dict() for event in structured_events]
    composer = Composer()
    renderer = Render()
    for action in ALL_VIEW_ACTIONS:
        legacy_image = OpticCompiler().compile(stream, action)
        canonical_image = renderer.render(composer.compose(stream, action))
        assert ImageChops.difference(legacy_image, canonical_image).getbbox() is None
    _, structured_events = stream.snapshot(0)
    after = [event.to_dict() for event in structured_events]
    assert after == before


def test_router_alias_preserves_checkpoint_parameter_names():
    router = ViewRouter(d_model=64, hidden_dim=128, num_blocks=1)
    keys = tuple(router.state_dict())
    assert "head_action.weight" in keys
    assert "head_action.bias" in keys


def test_readme_keeps_legacy_commands_and_canonical_wrappers():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for section in ("# ALFRED / EB-ALFRED", "# ALFWorld", "# Mind2Web"):
        assert section in readme
    assert "bash scripts/run_grpo_planner_alfworld.sh" in readme
    assert "bash scripts/run_grpo_router_alfworld.sh" in readme
    assert "bash scripts/alfred/smoke_test.sh" in readme
    assert "bash scripts/alfred/evaluate.sh" in readme
    assert "bash scripts/run_mind2web_planner_sft.sh" in readme
    assert (REPO_ROOT / "scripts/run_eb_alfred_memprism_router.sh").is_file()
    assert (REPO_ROOT / "scripts/run_eb_alfred_memcompiler_planner.sh").is_file()
