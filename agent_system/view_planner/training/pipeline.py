# Copyright 2026 MemCompiler Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""High-level Step A-D data generation flow for MemPrism."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional

import torch

from agent_system.event_stream.event_stream import EventStream
from agent_system.view_compiler.view_types import get_action_space_description
from agent_system.view_planner.training.candidate_verification import (
    CandidateScore,
    CandidateView,
    build_candidate_views,
    construct_dpo_pairs,
    score_candidates,
)
from agent_system.view_planner.training.bc_trainer import lightweight_structural_action_costs
from agent_system.view_planner.training.reference_actions import (
    CanonicalAction,
    reference_next_action_from_policy,
)
from agent_system.view_planner.training.teacher import (
    TeacherActionScore,
    build_action_conditioned_view_teacher_prompt,
    normalize_teacher_distribution,
    teacher_distribution_to_dense,
    teacher_rationales_for_logging,
    teacher_top_actions,
)


@dataclass
class TeacherTrainingRecord:
    """Step-B output saved for Step-D1 distillation."""

    z_t: torch.Tensor
    q_T: List[float]
    action_costs: List[float]
    teacher_top_actions: List[Any]
    rationales_for_logging: List[str]
    reference_next_action: CanonicalAction


@dataclass
class CandidateVerificationRecord:
    """Step-C output saved for DPO pair construction and logging."""

    candidate_actions: List[CandidateView]
    candidate_scores: List[CandidateScore]
    dpo_pairs: List[Dict[str, Any]]


class MemCompilerTrainingFlow:
    """Compatibility implementation of the MemPrism training-data flow."""

    def __init__(
        self,
        reference_policy_next_action: Callable[..., Any],
        view_teacher: Callable[..., Any],
        target_vlm_predict_action: Callable[..., Any],
        compiler: Any,
        target_vlm_spec: Optional[Mapping[str, Any]] = None,
        lambda_cost_verify: float = 0.05,
        candidate_k: int = 12,
        n_target_samples: int = 1,
        pair_margin: float = 0.25,
    ):
        self.reference_policy_next_action = reference_policy_next_action
        self.view_teacher = view_teacher
        self.target_vlm_predict_action = target_vlm_predict_action
        self.compiler = compiler
        self.target_vlm_spec = dict(target_vlm_spec or {})
        self.lambda_cost_verify = lambda_cost_verify
        self.candidate_k = candidate_k
        self.n_target_samples = n_target_samples
        self.pair_margin = pair_margin

    def step_a_reference_next_action(
        self,
        observation: Any,
        goal: Any,
        event_stream: EventStream,
    ) -> CanonicalAction:
        """Step A: save the canonical reference next action."""
        return reference_next_action_from_policy(
            self.reference_policy_next_action,
            observation,
            goal,
            event_stream,
        )

    def step_b_teacher_distribution(
        self,
        observation: Any,
        goal: Any,
        event_stream: EventStream,
        reference_next_action: Mapping[str, Any],
        z_t: torch.Tensor,
        top_k: int = 5,
    ) -> TeacherTrainingRecord:
        """Step B: query teacher and save only soft view labels for training."""
        prompt = build_action_conditioned_view_teacher_prompt(
            observation=observation,
            goal=goal,
            event_stream=event_stream,
            reference_next_action=reference_next_action,
            target_vlm_spec=self.target_vlm_spec,
            action_space_description=get_action_space_description(),
            top_k=top_k,
        )
        try:
            raw_teacher = self.view_teacher(prompt=prompt)
        except TypeError:
            raw_teacher = self.view_teacher(prompt)
        teacher_dist: List[TeacherActionScore] = normalize_teacher_distribution(
            raw_teacher,
            top_k=top_k,
        )
        return TeacherTrainingRecord(
            z_t=z_t,
            q_T=teacher_distribution_to_dense(teacher_dist),
            action_costs=lightweight_structural_action_costs(
                event_stream,
            ).tolist(),
            teacher_top_actions=teacher_top_actions(teacher_dist, k=min(3, top_k)),
            rationales_for_logging=teacher_rationales_for_logging(teacher_dist),
            reference_next_action=dict(reference_next_action),
        )

    def step_c_candidate_verification(
        self,
        observation: Any,
        goal: Any,
        event_stream: EventStream,
        reference_next_action: Mapping[str, Any],
        z_t: torch.Tensor,
        teacher_distribution: Any,
        distilled_planner: Any,
        env_idx: int = 0,
        seed: Optional[int] = None,
    ) -> CandidateVerificationRecord:
        """Step C: K=12 single-step target-VLM verification plus DPO pairs."""
        candidate_actions = build_candidate_views(
            z_t=z_t,
            teacher_dist=teacher_distribution,
            planner=distilled_planner,
            K=self.candidate_k,
            seed=seed,
        )
        candidate_scores = score_candidates(
            candidate_actions,
            compiler=self.compiler,
            event_stream=event_stream,
            observation=observation,
            goal=goal,
            reference_next_action=reference_next_action,
            target_vlm_predict_action=self.target_vlm_predict_action,
            env_idx=env_idx,
            n_samples=self.n_target_samples,
            lambda_cost=self.lambda_cost_verify,
        )
        dpo_pairs = construct_dpo_pairs(
            z_t=z_t,
            scored_candidates=candidate_scores,
            margin=self.pair_margin,
        )
        return CandidateVerificationRecord(
            candidate_actions=candidate_actions,
            candidate_scores=candidate_scores,
            dpo_pairs=dpo_pairs,
        )


MemPrismTrainingFlow = MemCompilerTrainingFlow
