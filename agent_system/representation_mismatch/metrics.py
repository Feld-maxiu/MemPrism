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

"""
Representation mismatch metrics  (Section 2.7)

RMR (Representation Mismatch Rate): fraction of failure decision points where
the predicted view action disagrees with the oracle view action.

Three orthogonal axes:
  - view_type_accuracy: τ agreement
  - scope_accuracy: σ agreement (given τ correct)
  - granularity_accuracy: γ agreement (given τ and σ correct)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from agent_system.view_compiler.view_types import ViewAction


# ===========================================================================
# RMR result container
# ===========================================================================

@dataclass
class RMRResult:
    """Aggregated representation mismatch diagnostics.

    Attributes
    ----------
    rmr : float
        Representation Mismatch Rate (0-1).  Fraction of failure points
        with view action disagreement.
    total_failures : int
        Total number of decision points where π_task produced a wrong action.
    total_mismatches : int
        Number of failure points where â_t ≠ a*_t.
    view_type_accuracy : float
        Fraction of all steps where τ prediction matches oracle.
    scope_accuracy : float
        Fraction of steps where σ matches, given τ matches.
    granularity_accuracy : float
        Fraction of steps where γ matches, given τ and σ match.
    view_type_mismatch_count : int
        Count attributed to view-type mismatch.
    scope_error_count : int
        Count attributed to scope error.
    granularity_error_count : int
        Count attributed to granularity error.
    total_steps : int
        Total number of decision steps evaluated.
    """

    rmr: float = 0.0
    total_failures: int = 0
    total_mismatches: int = 0
    view_type_accuracy: float = 0.0
    scope_accuracy: float = 0.0
    granularity_accuracy: float = 0.0
    view_type_mismatch_count: int = 0
    scope_error_count: int = 0
    granularity_error_count: int = 0
    total_steps: int = 0


# ===========================================================================
# Per-step comparison
# ===========================================================================

def compare_actions(
    predicted: ViewAction,
    oracle: ViewAction,
) -> Dict[str, bool]:
    """Compare predicted vs oracle view action on all three axes.

    Returns dict with:
      - tau_match: bool
      - sigma_match: bool
      - gamma_match: bool
      - exact_match: bool
    """
    tau_match = predicted.view_type == oracle.view_type
    sigma_match = (
        predicted.scope.time_window == oracle.scope.time_window
        and predicted.scope.outcome_filter == oracle.scope.outcome_filter
    )
    gamma_match = predicted.granularity == oracle.granularity
    exact_match = tau_match and sigma_match and gamma_match

    return {
        "tau_match": tau_match,
        "sigma_match": sigma_match,
        "gamma_match": gamma_match,
        "exact_match": exact_match,
    }


# ===========================================================================
# RMR computation
# ===========================================================================

def compute_rmr(
    predictions: List[ViewAction],
    oracle_actions: List[ViewAction],
    task_errors: List[bool],
) -> RMRResult:
    """Compute RMR and per-axis accuracy from rollout results.

    Parameters
    ----------
    predictions : list of ViewAction
        π_view predictions at each step.
    oracle_actions : list of ViewAction
        Oracle view actions a*_t (from OfflineLabeler).
    task_errors : list of bool
        Whether π_task produced a wrong environment action at this step.

    Returns
    -------
    RMRResult
    """
    assert len(predictions) == len(oracle_actions) == len(task_errors)

    n = len(predictions)
    total_steps = n
    total_failures = sum(task_errors)
    total_mismatches = 0

    correct_tau = 0
    correct_sigma_given_tau = 0
    correct_gamma_given_both = 0
    tau_correct_set = 0

    view_type_mismatch_count = 0
    scope_error_count = 0
    granularity_error_count = 0

    for i in range(n):
        pred = predictions[i]
        oracle = oracle_actions[i]
        is_error = task_errors[i]

        comp = compare_actions(pred, oracle)

        if comp["tau_match"]:
            correct_tau += 1
            tau_correct_set += 1
            if comp["sigma_match"]:
                correct_sigma_given_tau += 1
                if comp["gamma_match"]:
                    correct_gamma_given_both += 1

        # Hierarchical attribution on failure points (τ → σ → γ)
        if is_error:
            if not comp["tau_match"]:
                view_type_mismatch_count += 1
                total_mismatches += 1
            elif not comp["sigma_match"]:
                scope_error_count += 1
                total_mismatches += 1
            elif not comp["gamma_match"]:
                granularity_error_count += 1
                total_mismatches += 1
            # else: task error not due to view action mismatch (evidence/action error)

    rmr = total_mismatches / total_failures if total_failures > 0 else 0.0
    view_type_acc = correct_tau / n if n > 0 else 0.0
    scope_acc = correct_sigma_given_tau / tau_correct_set if tau_correct_set > 0 else 0.0
    granularity_acc = (
        correct_gamma_given_both / correct_sigma_given_tau
        if correct_sigma_given_tau > 0
        else 0.0
    )

    return RMRResult(
        rmr=rmr,
        total_failures=total_failures,
        total_mismatches=total_mismatches,
        view_type_accuracy=view_type_acc,
        scope_accuracy=scope_acc,
        granularity_accuracy=granularity_acc,
        view_type_mismatch_count=view_type_mismatch_count,
        scope_error_count=scope_error_count,
        granularity_error_count=granularity_error_count,
        total_steps=total_steps,
    )


# ===========================================================================
# Per-axis oracle consistency (independent of task errors)
# ===========================================================================

def compute_axis_accuracies(
    predictions: List[ViewAction],
    oracle_actions: List[ViewAction],
) -> Dict[str, float]:
    """Compute per-axis oracle agreement over all steps.

    Section 2.7: "We separately report three-axis oracle agreement rates
    to support fine-grained ablation."
    """
    n = len(predictions)
    if n == 0:
        return {"tau_acc": 0.0, "sigma_acc": 0.0, "gamma_acc": 0.0}

    tau_correct = 0
    sigma_correct = 0
    gamma_correct = 0

    for pred, oracle in zip(predictions, oracle_actions):
        comp = compare_actions(pred, oracle)
        if comp["tau_match"]:
            tau_correct += 1
        if comp["sigma_match"]:
            sigma_correct += 1
        if comp["gamma_match"]:
            gamma_correct += 1

    return {
        "tau_acc": tau_correct / n,
        "sigma_acc": sigma_correct / n,
        "gamma_acc": gamma_correct / n,
    }
