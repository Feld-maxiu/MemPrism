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
Hierarchical attribution protocol  (Section 2.7)

Each failure decision point is uniquely attributed to one of three categories:
  1. View-type mismatch  (τ̂ ≠ τ*)
  2. Scope error          (τ̂ = τ* but σ̂ ≠ σ*)
  3. Granularity error    (τ̂ = τ*, σ̂ = σ* but γ̂ ≠ γ*)

Attribution follows the hierarchical order τ → σ → γ using the formal
definitions from Section 2.7.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Tuple

from agent_system.view_compiler.view_types import ViewAction


# ===========================================================================
# Attribution category
# ===========================================================================

class MismatchCategory(Enum):
    """Result of hierarchical attribution for a single failure step."""
    VIEW_TYPE = "view_type"
    SCOPE = "scope"
    GRANULARITY = "granularity"
    NONE = "none"  # task error not attributable to view action mismatch


@dataclass
class AttributedStep:
    """A single decision step with its mismatch attribution.

    Attributes
    ----------
    step : int
        Step index.
    predicted : ViewAction
        π_view prediction.
    oracle : ViewAction
        Oracle view action a*_t.
    task_error : bool
        Whether π_task produced an incorrect environment action.
    category : MismatchCategory
        Attributed mismatch category.
    tau_match : bool
        Whether τ matched.
    sigma_match : bool
        Whether σ matched.
    gamma_match : bool
        Whether γ matched.
    """
    step: int
    predicted: ViewAction
    oracle: ViewAction
    task_error: bool
    category: MismatchCategory
    tau_match: bool
    sigma_match: bool
    gamma_match: bool


# ===========================================================================
# Attribution
# ===========================================================================

def attribute_step(
    step: int,
    predicted: ViewAction,
    oracle: ViewAction,
    task_error: bool,
) -> AttributedStep:
    """Attribute a single decision step.

    Section 2.7: Hierarchical protocol τ → σ → γ.
    """
    tau_match = predicted.view_type == oracle.view_type
    sigma_match = (
        tau_match
        and predicted.scope.time_window == oracle.scope.time_window
        and predicted.scope.outcome_filter == oracle.scope.outcome_filter
    )
    gamma_match = sigma_match and predicted.granularity == oracle.granularity

    if task_error:
        if not tau_match:
            category = MismatchCategory.VIEW_TYPE
        elif not sigma_match:
            category = MismatchCategory.SCOPE
        elif not gamma_match:
            category = MismatchCategory.GRANULARITY
        else:
            category = MismatchCategory.NONE
    else:
        category = MismatchCategory.NONE

    return AttributedStep(
        step=step,
        predicted=predicted,
        oracle=oracle,
        task_error=task_error,
        category=category,
        tau_match=tau_match,
        sigma_match=sigma_match,
        gamma_match=gamma_match,
    )


def attribute_rollout(
    predictions: List[ViewAction],
    oracle_actions: List[ViewAction],
    task_errors: List[bool],
) -> List[AttributedStep]:
    """Attribute all steps in a rollout.

    Returns a list of AttributedStep, one per decision point.
    """
    assert len(predictions) == len(oracle_actions) == len(task_errors)
    return [
        attribute_step(i, pred, oracle, err)
        for i, (pred, oracle, err) in enumerate(
            zip(predictions, oracle_actions, task_errors)
        )
    ]


def summarize_attributions(
    attributed: List[AttributedStep],
) -> Dict[MismatchCategory, int]:
    """Count attributions by category.

    Returns
    -------
    dict: {MismatchCategory: count}
    """
    counts = {cat: 0 for cat in MismatchCategory}
    for a in attributed:
        counts[a.category] += 1
    return counts


def get_mismatch_rate(attributed: List[AttributedStep]) -> float:
    """RMR = fraction of failure steps with a mismatch."""
    failure_steps = [a for a in attributed if a.task_error]
    if not failure_steps:
        return 0.0
    mismatches = sum(
        1 for a in failure_steps
        if a.category != MismatchCategory.NONE
    )
    return mismatches / len(failure_steps)
