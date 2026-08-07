# Copyright 2026 MemCompiler Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Training pipeline for pi_view.

Current flow:
Step A reference next action -> Step B action-conditioned view teacher ->
Step C single-step target-VLM verification -> Step D1 soft distillation ->
Step D2 DPO over a frozen distilled reference planner.
"""

from .bc_trainer import (
    BCTrainer,
    SoftDistillationDataset,
    SoftDistillationTrainer,
    ViewPlanningDataset,
    default_action_cost_prior,
    lightweight_structural_action_costs,
    visual_token_action_costs,
)
from .candidate_verification import (
    CandidateScore,
    CandidateView,
    build_candidate_views,
    build_candidates,
    construct_dpo_pairs,
    score_candidates,
)
from .joint_trainer import (
    DPOPairDataset,
    DPOTrainer,
    JointTrainer,
    PreferenceDataset,
    action_index_to_axes,
    action_index_to_factors,
    axis_to_action_index,
    factors_to_action_index,
)
from .pipeline import (
    CandidateVerificationRecord,
    MemCompilerTrainingFlow,
    MemPrismTrainingFlow,
    TeacherTrainingRecord,
)
from .offline_labeler import (
    OfflineLabeler,
    UtilityWeights,
    compute_view_cost,
    estimate_utility,
    generate_candidates,
    label_best_candidate,
    label_preference_pair,
)
from .reference_actions import (
    action_match_score,
    canonicalize_action,
    reference_next_action_from_policy,
)
from .teacher import (
    TeacherActionScore,
    build_action_conditioned_view_teacher_prompt,
    build_mind2web_action_conditioned_view_teacher_prompt,
    normalize_teacher_distribution,
    teacher_distribution_to_dense,
    teacher_rationales_for_logging,
    teacher_top_actions,
)

__all__ = [
    "OfflineLabeler",
    "UtilityWeights",
    "generate_candidates",
    "compute_view_cost",
    "estimate_utility",
    "label_best_candidate",
    "label_preference_pair",
    "BCTrainer",
    "ViewPlanningDataset",
    "SoftDistillationDataset",
    "SoftDistillationTrainer",
    "default_action_cost_prior",
    "lightweight_structural_action_costs",
    "visual_token_action_costs",
    "JointTrainer",
    "PreferenceDataset",
    "DPOPairDataset",
    "DPOTrainer",
    "action_index_to_axes",
    "action_index_to_factors",
    "axis_to_action_index",
    "factors_to_action_index",
    "MemCompilerTrainingFlow",
    "MemPrismTrainingFlow",
    "TeacherTrainingRecord",
    "CandidateVerificationRecord",
    "TeacherActionScore",
    "build_action_conditioned_view_teacher_prompt",
    "build_mind2web_action_conditioned_view_teacher_prompt",
    "normalize_teacher_distribution",
    "teacher_distribution_to_dense",
    "teacher_top_actions",
    "teacher_rationales_for_logging",
    "CandidateView",
    "CandidateScore",
    "build_candidate_views",
    "build_candidates",
    "score_candidates",
    "construct_dpo_pairs",
    "canonicalize_action",
    "action_match_score",
    "reference_next_action_from_policy",
]
