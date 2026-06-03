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

"""Tests for representation_mismatch: RMR metrics + attribution protocol."""

import pytest

from agent_system.representation_mismatch.metrics import (
    RMRResult,
    compare_actions,
    compute_rmr,
    compute_axis_accuracies,
)
from agent_system.representation_mismatch.attribution import (
    MismatchCategory,
    AttributedStep,
    attribute_step,
    attribute_rollout,
    summarize_attributions,
    get_mismatch_rate,
)
from agent_system.view_compiler.view_types import (
    ViewAction,
    ViewType,
    ViewScope,
    TimeWindow,
    EntityFilter,
    OutcomeFilter,
    Granularity,
)


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture
def timeline_action():
    return ViewAction(
        view_type=ViewType.TEMPORAL_TRACE,
        scope=ViewScope(TimeWindow.K1),
        granularity=Granularity.MEDIUM,
    )


@pytest.fixture
def causal_chain_action():
    return ViewAction(
        view_type=ViewType.DEPENDENCY_CHAIN,
        scope=ViewScope(TimeWindow.K2, EntityFilter.ACTIVE, OutcomeFilter.EXCEPTION),
        granularity=Granularity.FINE,
    )


@pytest.fixture
def diff_action():
    return ViewAction(
        view_type=ViewType.ENTITY_STATE,
        scope=ViewScope(TimeWindow.ALL, EntityFilter.NONE, OutcomeFilter.STATE_UPDATE),
        granularity=Granularity.COARSE,
    )


# ===========================================================================
# compare_actions
# ===========================================================================

class TestCompareActions:
    def test_exact_match(self, timeline_action):
        comp = compare_actions(timeline_action, timeline_action)
        assert comp["tau_match"]
        assert comp["sigma_match"]
        assert comp["gamma_match"]
        assert comp["exact_match"]

    def test_view_type_mismatch(self, timeline_action, causal_chain_action):
        comp = compare_actions(timeline_action, causal_chain_action)
        assert not comp["tau_match"]
        assert not comp["exact_match"]

    def test_scope_mismatch(self):
        a = ViewAction(
            view_type=ViewType.TEMPORAL_TRACE,
            scope=ViewScope(TimeWindow.K1),
            granularity=Granularity.MEDIUM,
        )
        b = ViewAction(
            view_type=ViewType.TEMPORAL_TRACE,
            scope=ViewScope(TimeWindow.K2),
            granularity=Granularity.MEDIUM,
        )
        comp = compare_actions(a, b)
        assert comp["tau_match"]
        assert not comp["sigma_match"]

    def test_granularity_mismatch(self):
        a = ViewAction(
            view_type=ViewType.TEMPORAL_TRACE,
            scope=ViewScope(TimeWindow.K1),
            granularity=Granularity.MEDIUM,
        )
        b = ViewAction(
            view_type=ViewType.TEMPORAL_TRACE,
            scope=ViewScope(TimeWindow.K1),
            granularity=Granularity.FINE,
        )
        comp = compare_actions(a, b)
        assert comp["tau_match"]
        assert comp["sigma_match"]
        assert not comp["gamma_match"]


# ===========================================================================
# RMR computation
# ===========================================================================

class TestRMR:
    def test_perfect_predictions(self, timeline_action):
        predictions = [timeline_action] * 10
        oracle = [timeline_action] * 10
        errors = [False] * 10  # no task errors
        result = compute_rmr(predictions, oracle, errors)
        assert result.rmr == 0.0
        assert result.total_mismatches == 0

    def test_all_mismatches_on_failures(self, timeline_action, causal_chain_action):
        predictions = [timeline_action] * 5
        oracle = [causal_chain_action] * 5
        errors = [True] * 5
        result = compute_rmr(predictions, oracle, errors)
        assert result.rmr == 1.0
        assert result.view_type_mismatch_count == 5

    def test_mixed_scenario(self, timeline_action, causal_chain_action):
        predictions = [
            timeline_action,       # τ match (correct)
            causal_chain_action,   # τ match (correct)
            timeline_action,       # τ mismatch (causal_chain is oracle)
        ]
        oracle = [
            timeline_action,
            causal_chain_action,
            causal_chain_action,
        ]
        errors = [False, False, True]  # Only step 2 is an error
        result = compute_rmr(predictions, oracle, errors)
        assert result.total_failures == 1
        assert result.view_type_mismatch_count == 1
        assert result.rmr == 1.0

    def test_failure_not_mismatch(self, timeline_action):
        """Task error where view action was correct → not a mismatch."""
        predictions = [timeline_action] * 3
        oracle = [timeline_action] * 3
        errors = [False, True, False]  # Step 1 has task error but view is correct
        result = compute_rmr(predictions, oracle, errors)
        assert result.rmr == 0.0
        assert result.total_mismatches == 0

    def test_scope_error_attribution(self):
        a_timeline_k1 = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.MEDIUM)
        a_timeline_k2 = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K2), Granularity.MEDIUM)
        predictions = [a_timeline_k1]
        oracle = [a_timeline_k2]
        errors = [True]
        result = compute_rmr(predictions, oracle, errors)
        assert result.scope_error_count == 1
        assert result.view_type_mismatch_count == 0

    def test_granularity_error_attribution(self):
        a_med = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.MEDIUM)
        a_fine = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.FINE)
        predictions = [a_med]
        oracle = [a_fine]
        errors = [True]
        result = compute_rmr(predictions, oracle, errors)
        assert result.granularity_error_count == 1

    def test_axis_accuracies(self, timeline_action, causal_chain_action):
        predictions = [timeline_action, timeline_action, causal_chain_action]
        oracle = [timeline_action, causal_chain_action, causal_chain_action]
        acc = compute_axis_accuracies(predictions, oracle)
        assert acc["tau_acc"] == 2/3
        assert acc["sigma_acc"] >= 0
        assert acc["gamma_acc"] >= 0

    def test_empty_input(self):
        result = compute_rmr([], [], [])
        assert result.total_steps == 0
        assert result.rmr == 0.0


# ===========================================================================
# Attribution protocol
# ===========================================================================

class TestAttribution:
    def test_attribute_step_view_type(self, timeline_action, causal_chain_action):
        a = attribute_step(0, timeline_action, causal_chain_action, task_error=True)
        assert a.category == MismatchCategory.VIEW_TYPE
        assert not a.tau_match

    def test_attribute_step_scope(self):
        a = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.MEDIUM)
        b = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K2), Granularity.MEDIUM)
        a = attribute_step(0, a, b, task_error=True)
        assert a.category == MismatchCategory.SCOPE
        assert a.tau_match and not a.sigma_match

    def test_attribute_step_granularity(self):
        a = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.MEDIUM)
        b = ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.FINE)
        a = attribute_step(0, a, b, task_error=True)
        assert a.category == MismatchCategory.GRANULARITY
        assert a.tau_match and a.sigma_match and not a.gamma_match

    def test_attribute_step_no_error(self, timeline_action, causal_chain_action):
        a = attribute_step(0, timeline_action, causal_chain_action, task_error=False)
        # No task error → category is NONE regardless of match
        assert a.category == MismatchCategory.NONE

    def test_attribute_step_exact_match(self, timeline_action):
        a = attribute_step(0, timeline_action, timeline_action, task_error=True)
        # Exact match but task error → NONE (error not due to view)
        assert a.category == MismatchCategory.NONE

    def test_attribute_rollout(self, timeline_action, causal_chain_action):
        predictions = [timeline_action, timeline_action, causal_chain_action]
        oracle = [timeline_action, causal_chain_action, causal_chain_action]
        errors = [False, True, False]
        attributed = attribute_rollout(predictions, oracle, errors)
        assert len(attributed) == 3
        # Step 0: no error → NONE
        assert attributed[0].category == MismatchCategory.NONE
        # Step 1: view_type mismatch + error → VIEW_TYPE
        assert attributed[1].category == MismatchCategory.VIEW_TYPE
        # Step 2: match + no error → NONE
        assert attributed[2].category == MismatchCategory.NONE

    def test_summarize_attributions(self):
        from agent_system.representation_mismatch.attribution import (
            summarize_attributions,
        )
        attributed = []
        summary = summarize_attributions(attributed)
        assert isinstance(summary, dict)
        assert MismatchCategory.VIEW_TYPE in summary
        assert MismatchCategory.SCOPE in summary
        assert MismatchCategory.GRANULARITY in summary
        assert MismatchCategory.NONE in summary

    def test_get_mismatch_rate(self):
        predictions = [ViewAction(ViewType.TEMPORAL_TRACE, ViewScope(TimeWindow.K1), Granularity.MEDIUM)] * 3
        oracle = [ViewAction(ViewType.ENTITY_STATE, ViewScope(TimeWindow.ALL), Granularity.COARSE)] * 3
        errors = [True, False, True]
        attributed = attribute_rollout(predictions, oracle, errors)
        rate = get_mismatch_rate(attributed)
        # 2 failures, both are mismatches → 1.0
        assert rate == 1.0

    def test_get_mismatch_rate_no_failures(self, timeline_action):
        predictions = [timeline_action] * 3
        oracle = [timeline_action] * 3
        errors = [False, False, False]
        attributed = attribute_rollout(predictions, oracle, errors)
        rate = get_mismatch_rate(attributed)
        assert rate == 0.0
