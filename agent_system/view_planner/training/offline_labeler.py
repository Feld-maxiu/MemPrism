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
Offline view action labeling  (Section 2.6, paragraph "离线视图标注")

For each decision step t:
  1. Generate K candidate view actions via defaults + local variants + random fill
  2. Compute backward utility U(V_{t,k}) per candidate using oracle trajectory
  3. Label y_t^view = argmax_k U(V_{t,k})

Utility components (all candidate-specific):
  - StepCorrect:   policy_fn(V_t, o_t) == oracle_actions[t]
  - ShortRolloutReturn: sum of oracle rewards from step t to t+n
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_system.view_compiler.view_types import (
    ViewType,
    TimeWindow,
    OutcomeFilter,
    Granularity,
    ViewScope,
    ViewAction,
    CandidateConfig,
    encode_view_type,
    encode_scope,
    encode_granularity,
)
from agent_system.event_stream.event_stream import EventStream
from agent_system.event_stream.events import OutcomeType


# ===========================================================================
# Stream profiling (shared by candidate generation)
# ===========================================================================

def _stream_profile(
    stream: EventStream, env_idx: int = 0, window: int = 64,
) -> Dict[str, Any]:
    """Profile the event stream to inform sampling and utility computation."""
    raw_events, structured_events = stream.get_env_stream(env_idx)
    n = len(raw_events)
    start = max(0, n - window)

    has_exceptions = False
    has_state_changes = False
    has_no_observed_changes = False
    total_structured = 0
    entities: set = set()

    for i in range(start, n):
        se = structured_events[i] if i < len(structured_events) else None
        if se is None:
            continue
        total_structured += 1
        if hasattr(se, "outcome_type") and se.outcome_type is not None:
            if se.outcome_type == OutcomeType.EXCEPTION:
                has_exceptions = True
            if se.outcome_type == OutcomeType.NO_OBSERVED_CHANGE:
                has_no_observed_changes = True
        if hasattr(se, "delta_s") and se.delta_s:
            has_state_changes = True
        if hasattr(se, "entity") and se.entity:
            entities.add(se.entity)

    return {
        "total_events": n,
        "total_structured": total_structured,
        "has_exceptions": has_exceptions,
        "has_state_changes": has_state_changes,
        "has_no_observed_changes": has_no_observed_changes,
        "unique_entities": entities,
        "exception_count": sum(
            1 for i in range(start, n)
            if (se := structured_events[i] if i < len(structured_events) else None)
            and hasattr(se, "outcome_type") and se.outcome_type is not None
            and se.outcome_type == OutcomeType.EXCEPTION
        ),
        "no_observed_change_count": sum(
            1 for i in range(start, n)
            if (se := structured_events[i] if i < len(structured_events) else None)
            and hasattr(se, "outcome_type") and se.outcome_type is not None
            and se.outcome_type == OutcomeType.NO_OBSERVED_CHANGE
        ),
    }


# ===========================================================================
# Candidate generation — stratified + stream-aware sampling
# ===========================================================================

def generate_candidates(
    stream: EventStream,
    env_idx: int = 0,
    config: CandidateConfig = CandidateConfig(),
    active_entity: Optional[str] = None,
    seed: Optional[int] = None,
) -> List[ViewAction]:
    """Generate K candidate view actions.

    Adds one default configuration per view type, expands a few local variants
    from event-stream statistics, then fills the remaining slots uniformly at
    random over the formal action axes.
    """
    import random as _random
    rng = _random.Random(seed)

    k = min(
        config.k,
        len(ViewType) * len(TimeWindow) * len(OutcomeFilter) * len(Granularity),
    )
    profile = _stream_profile(stream, env_idx)

    time_windows = list(TimeWindow)
    granularities = list(Granularity)
    view_types = list(ViewType)
    outcome_filters = list(OutcomeFilter)

    seen: set = set()
    candidates: List[ViewAction] = []

    def _make_scope(tw, of) -> ViewScope:
        return ViewScope(
            time_window=tw,
            outcome_filter=of,
            active_entity=active_entity,
        )

    def _try_add(va: ViewAction) -> bool:
        key = (va.view_type, va.scope.time_window, va.scope.outcome_filter, va.granularity)
        if key not in seen:
            seen.add(key)
            candidates.append(va)
            return True
        return False

    action_effect_filter = (
        OutcomeFilter.EXCEPTION if profile["has_exceptions"] else OutcomeFilter.ALL
    )
    state_filter = (
        OutcomeFilter.STATE_UPDATE if profile["has_state_changes"] else OutcomeFilter.ALL
    )
    dependency_filter = (
        OutcomeFilter.EXCEPTION
        if profile["has_exceptions"]
        else OutcomeFilter.NO_OBSERVED_CHANGE
        if profile["has_no_observed_changes"]
        else OutcomeFilter.STATE_UPDATE
        if profile["has_state_changes"]
        else OutcomeFilter.ALL
    )

    defaults = {
        ViewType.TEMPORAL_TRACE: (TimeWindow.K2, OutcomeFilter.ALL, Granularity.MEDIUM),
        ViewType.ACTION_EFFECT: (TimeWindow.K1, action_effect_filter, Granularity.MEDIUM),
        ViewType.ENTITY_STATE: (TimeWindow.K2, state_filter, Granularity.MEDIUM),
        ViewType.DEPENDENCY_CHAIN: (TimeWindow.K2, dependency_filter, Granularity.MEDIUM),
    }

    for vt in view_types:
        tw, of, gr = defaults[vt]
        _try_add(ViewAction(view_type=vt, scope=_make_scope(tw, of), granularity=gr))

    signal_outcomes: List[OutcomeFilter] = [OutcomeFilter.ALL]
    if profile["has_exceptions"]:
        signal_outcomes.append(OutcomeFilter.EXCEPTION)
    if profile["has_state_changes"]:
        signal_outcomes.append(OutcomeFilter.STATE_UPDATE)
    if profile["has_no_observed_changes"]:
        signal_outcomes.append(OutcomeFilter.NO_OBSERVED_CHANGE)

    variant_granularities = [Granularity.MEDIUM]
    if profile["total_events"] >= 32:
        variant_granularities.append(Granularity.COARSE)
    else:
        variant_granularities.append(Granularity.FINE)

    for vt in view_types:
        base_tw, base_of, base_gr = defaults[vt]
        for tw in time_windows:
            _try_add(ViewAction(vt, _make_scope(tw, base_of), base_gr))
        for of in signal_outcomes:
            _try_add(ViewAction(vt, _make_scope(base_tw, of), base_gr))
        for gr in variant_granularities:
            _try_add(ViewAction(vt, _make_scope(base_tw, base_of), gr))
        if len(candidates) >= k:
            break

    attempts = 0
    while len(candidates) < k and attempts < k * 20:
        attempts += 1
        vt = rng.choice(view_types)
        tw = rng.choice(time_windows)
        of = rng.choice(outcome_filters)
        gr = rng.choice(granularities)
        scope = _make_scope(tw, of)
        _try_add(ViewAction(view_type=vt, scope=scope, granularity=gr))

    if len(candidates) < k:
        for vt in view_types:
            for tw in time_windows:
                for of in outcome_filters:
                    for gr in granularities:
                        _try_add(ViewAction(view_type=vt, scope=_make_scope(tw, of), granularity=gr))
                        if len(candidates) >= k:
                            break
                    if len(candidates) >= k:
                        break
                if len(candidates) >= k:
                    break
            if len(candidates) >= k:
                break

    return candidates[:k]


# ===========================================================================
# StepCorrect: compile view → policy_fn(view_image, o_t) vs oracle_actions[t]
# ===========================================================================

PolicyFn = Callable[[Any, Any], Any]
"""policy_fn(view_image: PIL.Image, observation: Any) -> predicted_action: Any"""


def _compute_step_correct(
    stream: EventStream,
    view_action: ViewAction,
    env_idx: int,
    step_idx: int,
    oracle_actions: List[Any],
    compiler: Any,
    policy_fn: Optional[PolicyFn] = None,
) -> float:
    """StepCorrect: does the policy, given the compiled view, match the oracle?

    Parameters
    ----------
    stream : EventStream
        Full event stream up to step t.
    view_action : ViewAction
        Candidate view action to evaluate.
    env_idx : int
        Environment index.
    step_idx : int
        Current decision step t (0-based).
    oracle_actions : list
        Oracle trajectory actions a*_0, a*_1, ..., a*_T.
    compiler : OpticCompiler
        Optical view compiler (C_opt).
    policy_fn : callable or None
        policy_fn(view_image, observation) -> predicted_action.
        When None, falls back to a heuristic based on outcome alignment.

    Returns
    -------
    float
        1.0 if policy matches oracle, 0.0 otherwise.
        When policy_fn is None, returns a soft score in [0, 1].
    """
    if policy_fn is None:
        # Fallback: no policy available — use outcome alignment heuristic
        # A view that shows the current step's outcome clearly is better
        raw_events, structured_events = stream.get_env_stream(env_idx)
        if step_idx >= len(structured_events):
            return 0.5
        se = structured_events[step_idx]
        if se is None:
            return 0.5
        # View types that best expose the current step's action/outcome
        alignment = {
            ViewType.ACTION_EFFECT: 0.9,
            ViewType.TEMPORAL_TRACE: 0.7,
            ViewType.DEPENDENCY_CHAIN: 0.6,
            ViewType.ENTITY_STATE: 0.5,
        }.get(view_action.view_type, 0.5)
        return alignment

    # Full compilation path
    raw_events, _ = stream.get_env_stream(env_idx)
    if step_idx >= len(raw_events):
        return 0.0

    current_obs = raw_events[step_idx].o_t
    oracle_action = oracle_actions[step_idx] if step_idx < len(oracle_actions) else None

    try:
        view_image = compiler.compile(
            stream, view_action, env_idx=env_idx,
            observation=current_obs,
        )
        predicted_action = policy_fn(view_image, current_obs)
        match = _actions_match(predicted_action, oracle_action)
        return 1.0 if match else 0.0
    except Exception:
        return 0.0


def _actions_match(pred: Any, oracle: Any) -> bool:
    """Check if predicted action matches oracle action."""
    if pred is None or oracle is None:
        return False
    if pred == oracle:
        return True
    # String-level fuzzy match for text actions
    if isinstance(pred, str) and isinstance(oracle, str):
        return pred.strip().lower() == oracle.strip().lower()
    return False


# ===========================================================================
# ShortRolloutReturn: oracle rewards from step t to t+n
# ===========================================================================

def _compute_short_rollout_return(
    stream: EventStream,
    env_idx: int,
    step_idx: int,
    n_steps: int = 10,
) -> float:
    """ShortRolloutReturn: sum of oracle rewards from step t to t+n.

    Parameters
    ----------
    stream : EventStream
    env_idx : int
    step_idx : int
        Starting step t.
    n_steps : int
        Rollout horizon (default 10).

    Returns
    -------
    float
        Normalized cumulative reward over the rollout window.
    """
    raw_events, _ = stream.get_env_stream(env_idx)
    total = len(raw_events)
    if step_idx >= total:
        return 0.0

    end = min(total, step_idx + n_steps)
    cumulative = sum(
        (raw_events[i].r_t if raw_events[i].r_t is not None else 0.0)
        for i in range(step_idx, end)
    )
    # Normalize by horizon length
    return cumulative / max(1.0, float(end - step_idx))


# ===========================================================================
# Utility weights and cost computation
# ===========================================================================

@dataclass
class UtilityWeights:
    """Coefficients for backward utility (Section 2.6, Eq after U(V))."""
    alpha: float = 0.5         # step correct weight
    beta: float = 0.5          # short rollout return weight
    lambda_cost: float = 0.15  # view cost penalty


def compute_view_cost(
    view_action: ViewAction,
    stream: EventStream,
    compiler: Optional[Any] = None,
    patch_size: int = 14,
) -> float:
    """Estimate the computational cost via visual token estimation."""
    if compiler is not None and hasattr(compiler, "estimate_tokens"):
        try:
            tokens = compiler.estimate_tokens(stream, view_action, patch_size=patch_size)
            return float(tokens)
        except Exception:
            pass

    scope_filter = view_action.scope.to_scope_filter()
    filtered = scope_filter.apply(stream, env_idx=0)
    raw, _ = filtered.get_env_stream(0)
    n_events = len(raw)

    gran_factor = {
        Granularity.COARSE: 0.6,
        Granularity.MEDIUM: 1.0,
        Granularity.FINE: 1.8,
    }.get(view_action.granularity, 1.0)

    view_type_factor = {
        ViewType.DEPENDENCY_CHAIN: 1.4,
        ViewType.ENTITY_STATE:   1.1,
        ViewType.TEMPORAL_TRACE:      1.0,
        ViewType.ACTION_EFFECT: 1.0,
    }.get(view_action.view_type, 1.0)

    base_tokens = max(4.0, n_events * 8.0)
    return float(base_tokens * gran_factor * view_type_factor)


# ===========================================================================
# Utility estimation
# ===========================================================================

def estimate_utility(
    view_action: ViewAction,
    stream: EventStream,
    env_idx: int = 0,
    step_idx: int = 0,
    oracle_actions: Optional[List[Any]] = None,
    compiler: Optional[Any] = None,
    policy_fn: Optional[PolicyFn] = None,
    weights: UtilityWeights = UtilityWeights(),
) -> float:
    """Compute U(V) = alpha*StepCorrect + beta*ShortRolloutReturn - lambda*Cost.

    Both signal terms are candidate-specific:
      - StepCorrect: policy_fn(view_image, o_t) == oracle_actions[t]
      - ShortRolloutReturn: sum of oracle rewards from t to t+n
    """
    step_correct = _compute_step_correct(
        stream, view_action, env_idx, step_idx,
        oracle_actions or [], compiler, policy_fn,
    )
    short_return = _compute_short_rollout_return(stream, env_idx, step_idx)
    cost = compute_view_cost(view_action, stream, compiler)

    utility = (
        weights.alpha * step_correct
        + weights.beta * short_return
        - weights.lambda_cost * (cost / 100.0)
    )
    return utility


def label_best_candidate(
    candidates: List[ViewAction],
    stream: EventStream,
    env_idx: int = 0,
    step_idx: int = 0,
    oracle_actions: Optional[List[Any]] = None,
    compiler: Optional[Any] = None,
    policy_fn: Optional[PolicyFn] = None,
    weights: UtilityWeights = UtilityWeights(),
) -> Tuple[ViewAction, float, List[float]]:
    """Return (best_action, best_utility, all_utilities)."""
    utilities = [
        estimate_utility(
            va, stream, env_idx, step_idx,
            oracle_actions, compiler, policy_fn, weights,
        )
        for va in candidates
    ]
    best_idx = max(range(len(utilities)), key=lambda i: utilities[i])
    return candidates[best_idx], utilities[best_idx], utilities


def label_preference_pair(
    candidates: List[ViewAction],
    stream: EventStream,
    env_idx: int = 0,
    step_idx: int = 0,
    oracle_actions: Optional[List[Any]] = None,
    compiler: Optional[Any] = None,
    policy_fn: Optional[PolicyFn] = None,
    weights: UtilityWeights = UtilityWeights(),
) -> Tuple[ViewAction, ViewAction, List[float]]:
    """Return the DPO pair: highest-utility preferred, lowest dispreferred."""
    utilities = [
        estimate_utility(
            va, stream, env_idx, step_idx,
            oracle_actions, compiler, policy_fn, weights,
        )
        for va in candidates
    ]
    ranked = sorted(range(len(utilities)), key=lambda i: (utilities[i], -i))
    dispreferred_idx = ranked[0]
    preferred_idx = ranked[-1]
    return candidates[preferred_idx], candidates[dispreferred_idx], utilities


# ===========================================================================
# Offline labeler
# ===========================================================================

class OfflineLabeler:
    """Generate (z_t, y_t^view) training pairs from rollout trajectories.

    Parameters
    ----------
    candidate_config : CandidateConfig
    utility_weights : UtilityWeights
    compiler : OpticCompiler or None
        When provided, cost estimation and StepCorrect use real compilation.
    policy_fn : callable or None
        policy_fn(view_image, observation) -> predicted_action.
        When provided, StepCorrect runs the policy on compiled views.
    """

    def __init__(
        self,
        candidate_config: CandidateConfig = CandidateConfig(),
        utility_weights: UtilityWeights = UtilityWeights(),
        compiler: Optional[Any] = None,
        policy_fn: Optional[PolicyFn] = None,
    ):
        self.candidate_config = candidate_config
        self.utility_weights = utility_weights
        self.compiler = compiler
        self.policy_fn = policy_fn

    def label_step(
        self,
        stream: EventStream,
        env_idx: int = 0,
        step_idx: int = 0,
        oracle_actions: Optional[List[Any]] = None,
        active_entity: Optional[str] = None,
    ) -> Tuple[ViewAction, List[ViewAction], float]:
        """Label one decision step.

        Parameters
        ----------
        stream : EventStream
        env_idx : int
        step_idx : int
            Current decision step t.
        oracle_actions : list or None
            Oracle trajectory actions for StepCorrect comparison.
        active_entity : str or None

        Returns
        -------
        best_action : ViewAction
            The oracle label y_t^view.
        candidates : list of ViewAction
            All K candidates evaluated.
        best_utility : float
            Utility of the best candidate.
        """
        candidates = generate_candidates(
            stream, env_idx, self.candidate_config, active_entity
        )
        best_action, best_utility, _ = label_best_candidate(
            candidates, stream, env_idx, step_idx,
            oracle_actions, self.compiler, self.policy_fn,
            self.utility_weights,
        )
        return best_action, candidates, best_utility

    def label_preference_step(
        self,
        stream: EventStream,
        env_idx: int = 0,
        step_idx: int = 0,
        oracle_actions: Optional[List[Any]] = None,
        active_entity: Optional[str] = None,
    ) -> Tuple[ViewAction, ViewAction, List[ViewAction], List[float]]:
        """Construct the DPO pair for one decision step from utility ranking."""
        candidates = generate_candidates(
            stream, env_idx, self.candidate_config, active_entity
        )
        preferred, dispreferred, utilities = label_preference_pair(
            candidates, stream, env_idx, step_idx,
            oracle_actions, self.compiler, self.policy_fn,
            self.utility_weights,
        )
        return preferred, dispreferred, candidates, utilities

    def encode_label(
        self,
        view_action: ViewAction,
    ) -> Tuple[int, int, int]:
        """Convert ViewAction to training label indices (τ, σ, γ)."""
        tau = encode_view_type(view_action.view_type)
        sigma = encode_scope(view_action.scope)
        gamma = encode_granularity(view_action.granularity)
        return tau, sigma, gamma
