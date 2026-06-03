# Copyright 2026 MemCompiler Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Target-VLM-aware single-step candidate verification.

This module deliberately does not run full PPO rollout.  For each decision
state it builds K=12 candidate view actions, compiles each view once, asks a
frozen target VLM for a next action, and scores that action against the
canonical reference next action.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import torch

from agent_system.event_stream.event_stream import EventStream
from agent_system.view_compiler.view_types import (
    ALL_VIEW_ACTIONS,
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewScope,
    ViewType,
    view_action_from_dict,
    view_action_to_dict,
)
from agent_system.view_planner.training.reference_actions import (
    action_match_score,
    canonicalize_action,
)
from agent_system.view_planner.training.teacher import (
    TeacherActionScore,
    normalize_teacher_distribution,
    teacher_top_actions,
)


@dataclass(frozen=True)
class CandidateView:
    """A candidate view action and the source that proposed it."""

    a_view: ViewAction
    source: str

    def to_record(self) -> Dict[str, Any]:
        return {
            "a_view": view_action_to_dict(self.a_view),
            "source": self.source,
        }


@dataclass(frozen=True)
class CandidateScore:
    """Single-step target-VLM verification result for one candidate."""

    a_view: ViewAction
    source: str
    AMR: float
    cost_norm: float
    score: float
    pred_actions: List[Dict[str, Any]]

    def to_record(self) -> Dict[str, Any]:
        return {
            "a_view": view_action_to_dict(self.a_view),
            "source": self.source,
            "AMR": float(self.AMR),
            "cost_norm": float(self.cost_norm),
            "score": float(self.score),
            "pred_actions": self.pred_actions,
        }


def _coerce_teacher_distribution(raw: Any) -> List[TeacherActionScore]:
    if raw is None:
        return []
    if isinstance(raw, Sequence) and all(isinstance(x, TeacherActionScore) for x in raw):
        return list(raw)
    return normalize_teacher_distribution(raw)


def _coerce_candidate_views(candidates: Sequence[Any]) -> List[CandidateView]:
    out: List[CandidateView] = []
    for item in candidates:
        if isinstance(item, CandidateView):
            out.append(item)
        elif isinstance(item, ViewAction):
            out.append(CandidateView(item, "unknown"))
        elif isinstance(item, dict) and "a_view" in item:
            action = item["a_view"]
            if not isinstance(action, ViewAction):
                action = view_action_from_dict(action)
            out.append(CandidateView(action, item.get("source", "unknown")))
        else:
            raise TypeError(f"Unsupported candidate item: {item!r}")
    return out


def deduplicate_candidate_views(candidates: Iterable[CandidateView]) -> List[CandidateView]:
    """Deduplicate by formal 144-way action index, preserving first source."""
    seen = set()
    out: List[CandidateView] = []
    for candidate in candidates:
        idx = candidate.a_view.action_index
        if idx in seen:
            continue
        seen.add(idx)
        out.append(candidate)
    return out


def random_action(
    action_space: Sequence[ViewAction] = ALL_VIEW_ACTIONS,
    rng: Optional[random.Random] = None,
) -> ViewAction:
    rng = rng or random
    return rng.choice(list(action_space))


def sample_change_tau(
    anchor: ViewAction,
    action_space: Sequence[ViewAction] = ALL_VIEW_ACTIONS,
    n: int = 1,
    rng: Optional[random.Random] = None,
) -> List[ViewAction]:
    rng = rng or random
    pool = [
        a for a in action_space
        if a.scope.time_window == anchor.scope.time_window
        and a.scope.outcome_filter == anchor.scope.outcome_filter
        and a.granularity == anchor.granularity
        and a.view_type != anchor.view_type
    ]
    rng.shuffle(pool)
    return pool[:n]


def sample_change_sigma(
    anchor: ViewAction,
    action_space: Sequence[ViewAction] = ALL_VIEW_ACTIONS,
    n: int = 1,
    rng: Optional[random.Random] = None,
) -> List[ViewAction]:
    rng = rng or random
    pool = [
        a for a in action_space
        if a.view_type == anchor.view_type
        and a.granularity == anchor.granularity
        and (
            a.scope.time_window != anchor.scope.time_window
            or a.scope.outcome_filter != anchor.scope.outcome_filter
        )
    ]
    rng.shuffle(pool)
    return pool[:n]


def sample_change_gamma(
    anchor: ViewAction,
    action_space: Sequence[ViewAction] = ALL_VIEW_ACTIONS,
    n: int = 1,
    rng: Optional[random.Random] = None,
) -> List[ViewAction]:
    rng = rng or random
    pool = [
        a for a in action_space
        if a.view_type == anchor.view_type
        and a.scope.time_window == anchor.scope.time_window
        and a.scope.outcome_filter == anchor.scope.outcome_filter
        and a.granularity != anchor.granularity
    ]
    rng.shuffle(pool)
    return pool[:n]


def stratified_random_actions(
    action_space: Sequence[ViewAction] = ALL_VIEW_ACTIONS,
    n: int = 3,
    rng: Optional[random.Random] = None,
    existing: Optional[Sequence[CandidateView]] = None,
) -> List[ViewAction]:
    """Sample random actions while spreading choices across tau values."""
    rng = rng or random
    existing = existing or []
    counts = {vt: 0 for vt in ViewType}
    for candidate in existing:
        counts[candidate.a_view.view_type] += 1

    by_tau: Dict[ViewType, List[ViewAction]] = {vt: [] for vt in ViewType}
    for action in action_space:
        by_tau[action.view_type].append(action)

    out: List[ViewAction] = []
    for _ in range(n):
        tau = min(counts, key=lambda vt: (counts[vt], rng.random()))
        action = rng.choice(by_tau[tau])
        out.append(action)
        counts[tau] += 1
    return out


def _planner_top_actions(
    planner: Any,
    z_t: torch.Tensor,
    k: int = 3,
) -> List[ViewAction]:
    if planner is None or z_t is None:
        return []
    if hasattr(planner, "top_k_actions"):
        actions = planner.top_k_actions(z_t, k=k)
        if actions and isinstance(actions[0], list):
            return list(actions[0])
        return list(actions)
    if hasattr(planner, "forward_joint_logits"):
        with torch.no_grad():
            logits = planner.forward_joint_logits(z_t)
            indices = torch.topk(logits, k=k, dim=-1).indices[0].cpu().tolist()
        return [ALL_VIEW_ACTIONS[int(i)] for i in indices]
    return []


def build_candidate_views(
    z_t: Optional[torch.Tensor],
    teacher_dist: Any,
    planner: Any,
    action_space: Sequence[ViewAction] = ALL_VIEW_ACTIONS,
    K: int = 12,
    seed: Optional[int] = None,
) -> List[CandidateView]:
    """Build K=12 candidate view actions with source labels."""
    rng = random.Random(seed)
    candidates: List[CandidateView] = []
    teacher_distribution = _coerce_teacher_distribution(teacher_dist)

    for action in teacher_top_actions(teacher_distribution, k=3):
        candidates.append(CandidateView(action, "teacher"))

    for action in _planner_top_actions(planner, z_t, k=3):
        candidates.append(CandidateView(action, "planner"))

    candidates = deduplicate_candidate_views(candidates)
    anchor = candidates[0].a_view if candidates else random_action(action_space, rng)

    for action in sample_change_tau(anchor, action_space, n=1, rng=rng):
        candidates.append(CandidateView(action, "axis_perturb_tau"))
    for action in sample_change_sigma(anchor, action_space, n=1, rng=rng):
        candidates.append(CandidateView(action, "axis_perturb_sigma"))
    for action in sample_change_gamma(anchor, action_space, n=1, rng=rng):
        candidates.append(CandidateView(action, "axis_perturb_gamma"))

    for action in stratified_random_actions(action_space, n=3, rng=rng, existing=candidates):
        candidates.append(CandidateView(action, "random"))

    candidates = deduplicate_candidate_views(candidates)

    attempts = 0
    while len(candidates) < K and attempts < K * 50:
        attempts += 1
        action = stratified_random_actions(
            action_space, n=1, rng=rng, existing=candidates,
        )[0]
        candidates.append(CandidateView(action, "random_fill"))
        candidates = deduplicate_candidate_views(candidates)

    if len(candidates) < K:
        for action in action_space:
            candidates.append(CandidateView(action, "random_fill"))
            candidates = deduplicate_candidate_views(candidates)
            if len(candidates) >= K:
                break

    return candidates[:K]


def build_candidates(
    z_t: Optional[torch.Tensor],
    teacher_dist: Any,
    planner: Any,
    action_space: Sequence[ViewAction] = ALL_VIEW_ACTIONS,
    K: int = 12,
    seed: Optional[int] = None,
) -> List[ViewAction]:
    """Compatibility wrapper returning only actions."""
    return [
        candidate.a_view
        for candidate in build_candidate_views(
            z_t, teacher_dist, planner, action_space=action_space, K=K, seed=seed,
        )
    ]


def compile_view(
    compiler: Any,
    event_stream: EventStream,
    a_view: ViewAction,
    observation: Any = None,
    goal: Any = None,
    env_idx: int = 0,
) -> Any:
    """Compile V = C_opt(E_le_t, a_view)."""
    return compiler.compile(
        event_stream,
        a_view,
        env_idx=env_idx,
        observation=observation,
        task_goal=goal,
    )


def _call_target_vlm(
    target_vlm_predict_action: Optional[Callable[..., Any]],
    observation: Any,
    goal: Any,
    view: Any,
) -> Any:
    if target_vlm_predict_action is None:
        return None
    try:
        return target_vlm_predict_action(
            observation=observation,
            goal=goal,
            view=view,
        )
    except TypeError:
        try:
            return target_vlm_predict_action(observation, goal, view)
        except TypeError:
            return target_vlm_predict_action(view, observation)


def _estimate_view_cost(
    compiler: Any,
    event_stream: EventStream,
    a_view: ViewAction,
    env_idx: int = 0,
) -> float:
    if compiler is not None and hasattr(compiler, "estimate_tokens"):
        try:
            return float(compiler.estimate_tokens(event_stream, a_view, env_idx=env_idx))
        except Exception:
            pass

    filtered = a_view.scope.to_scope_filter().apply(event_stream, env_idx=env_idx)
    raw_events, _ = filtered.get_env_stream(0)
    n_events = len(raw_events)
    granularity_factor = {
        Granularity.COARSE: 0.6,
        Granularity.MEDIUM: 1.0,
        Granularity.FINE: 1.8,
    }[a_view.granularity]
    view_factor = {
        ViewType.TEMPORAL_TRACE: 1.0,
        ViewType.ENTITY_STATE: 1.1,
        ViewType.ACTION_EFFECT: 1.0,
        ViewType.DEPENDENCY_CHAIN: 1.4,
    }[a_view.view_type]
    return max(1.0, float(n_events) * granularity_factor * view_factor)


def normalized_num_events_or_visual_tokens(
    compiler: Any,
    event_stream: EventStream,
    a_view: ViewAction,
    env_idx: int = 0,
    denominator: float = 1000.0,
) -> float:
    """Simple cost proxy normalized to roughly [0, 1]."""
    raw_cost = _estimate_view_cost(compiler, event_stream, a_view, env_idx=env_idx)
    if denominator <= 0:
        return 0.0
    return max(0.0, min(1.0, raw_cost / denominator))


def score_candidates(
    candidates: Sequence[Any],
    compiler: Any,
    event_stream: EventStream,
    observation: Any,
    goal: Any,
    reference_next_action: Any,
    target_vlm_predict_action: Optional[Callable[..., Any]],
    env_idx: int = 0,
    n_samples: int = 1,
    lambda_cost: float = 0.05,
) -> List[CandidateScore]:
    """Verify candidates with a frozen target VLM on a single decision step."""
    candidate_views = _coerce_candidate_views(candidates)
    raw_records: List[Dict[str, Any]] = []

    for candidate in candidate_views:
        view = compile_view(
            compiler,
            event_stream,
            candidate.a_view,
            observation=observation,
            goal=goal,
            env_idx=env_idx,
        )
        pred_actions: List[Dict[str, Any]] = []
        matches: List[float] = []
        for _ in range(max(1, n_samples)):
            pred = _call_target_vlm(target_vlm_predict_action, observation, goal, view)
            pred_action = canonicalize_action(pred)
            pred_actions.append(pred_action)
            matches.append(action_match_score(pred_action, reference_next_action))
        raw_records.append({
            "candidate": candidate,
            "AMR": sum(matches) / len(matches),
            "raw_cost": _estimate_view_cost(compiler, event_stream, candidate.a_view, env_idx),
            "pred_actions": pred_actions,
        })

    max_cost = max((x["raw_cost"] for x in raw_records), default=1.0)
    if max_cost <= 0:
        max_cost = 1.0

    scored: List[CandidateScore] = []
    for item in raw_records:
        cost_norm = float(item["raw_cost"]) / max_cost
        score = float(item["AMR"]) - lambda_cost * cost_norm
        candidate = item["candidate"]
        scored.append(CandidateScore(
            a_view=candidate.a_view,
            source=candidate.source,
            AMR=float(item["AMR"]),
            cost_norm=cost_norm,
            score=score,
            pred_actions=item["pred_actions"],
        ))
    return scored


def select_positive(scored_candidates: Sequence[CandidateScore]) -> CandidateScore:
    """Select a_plus by AMR first, then lower cost."""
    if not scored_candidates:
        raise ValueError("scored_candidates must be non-empty")
    return sorted(scored_candidates, key=lambda x: (-x.AMR, x.cost_norm, -x.score))[0]


def _eligible_negative(
    plus: CandidateScore,
    candidate: CandidateScore,
    margin: float,
) -> bool:
    return (
        candidate.a_view.action_index != plus.a_view.action_index
        and plus.AMR > candidate.AMR
        and plus.score - candidate.score >= margin
    )


def _pair_record(
    z_t: Any,
    plus: CandidateScore,
    minus: CandidateScore,
    pair_type: str,
    margin: float,
) -> Dict[str, Any]:
    return {
        "z_t": z_t,
        "a_plus": view_action_to_dict(plus.a_view),
        "a_minus": view_action_to_dict(minus.a_view),
        "pair_type": pair_type,
        "metadata": {
            "AMR_plus": plus.AMR,
            "AMR_minus": minus.AMR,
            "score_plus": plus.score,
            "score_minus": minus.score,
            "cost_plus": plus.cost_norm,
            "cost_minus": minus.cost_norm,
            "margin": margin,
            "source_plus": plus.source,
            "source_minus": minus.source,
        },
    }


def construct_dpo_pairs(
    z_t: Any,
    scored_candidates: Sequence[CandidateScore],
    margin: float = 0.25,
) -> List[Dict[str, Any]]:
    """Construct up to two DPO pairs from Step-C candidate scores."""
    plus = select_positive(scored_candidates)
    pairs: List[Dict[str, Any]] = []

    hard_sources = {"teacher", "planner", "axis_perturb_tau", "axis_perturb_sigma", "axis_perturb_gamma"}
    hard_pool = [
        c for c in scored_candidates
        if c.source in hard_sources and _eligible_negative(plus, c, margin)
    ]
    if hard_pool:
        minus = max(hard_pool, key=lambda x: x.score)
        pairs.append(_pair_record(z_t, plus, minus, "hard_negative", margin))

    random_pool = [
        c for c in scored_candidates
        if c.source.startswith("random") and _eligible_negative(plus, c, margin)
    ]
    if random_pool:
        minus = max(random_pool, key=lambda x: x.score)
        pairs.append(_pair_record(z_t, plus, minus, "random_negative", margin))

    return pairs


def summarize_validation_scores(
    scored_candidates: Sequence[CandidateScore],
) -> Dict[str, Any]:
    """Summarize AMR/cost and axis distributions for validation logging."""
    if not scored_candidates:
        return {
            "target_vlm_amr": 0.0,
            "average_cost": 0.0,
            "tau_distribution": {},
            "sigma_distribution": {},
            "gamma_distribution": {},
        }

    n = float(len(scored_candidates))
    tau: Dict[str, float] = {}
    sigma: Dict[str, float] = {}
    gamma: Dict[str, float] = {}
    for item in scored_candidates:
        action = view_action_to_dict(item.a_view)
        tau[action["tau"]] = tau.get(action["tau"], 0.0) + 1.0 / n
        sigma_key = f'{action["window"]}/{action["filter"]}'
        sigma[sigma_key] = sigma.get(sigma_key, 0.0) + 1.0 / n
        gamma[action["gamma"]] = gamma.get(action["gamma"], 0.0) + 1.0 / n

    return {
        "target_vlm_amr": sum(x.AMR for x in scored_candidates) / n,
        "average_cost": sum(x.cost_norm for x in scored_candidates) / n,
        "tau_distribution": tau,
        "sigma_distribution": sigma,
        "gamma_distribution": gamma,
    }
