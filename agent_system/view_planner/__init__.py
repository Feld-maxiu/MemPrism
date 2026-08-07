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

"""MemPrism Router implementation and compatibility exports."""

from .encoder import (
    DEFAULT_MINILM_CACHE_FOLDER,
    DEFAULT_MINILM_MODEL_NAME,
    EventWindowSummarizer,
    GLOBAL_STATS_KEYS,
    MiniLMTextEncoder,
    PositionalEncoding,
    ViewEncoder,
    VisionEncoder,
    extract_global_stats,
)
from .planner import ViewPlanner

ViewRouter = ViewPlanner

from .training import (
    BCTrainer,
    CandidateVerificationRecord,
    CandidateScore,
    CandidateView,
    DPOPairDataset,
    DPOTrainer,
    JointTrainer,
    MemCompilerTrainingFlow,
    MemPrismTrainingFlow,
    OfflineLabeler,
    PreferenceDataset,
    SoftDistillationDataset,
    SoftDistillationTrainer,
    TeacherActionScore,
    TeacherTrainingRecord,
    UtilityWeights,
    ViewPlanningDataset,
    action_match_score,
    build_action_conditioned_view_teacher_prompt,
    build_mind2web_action_conditioned_view_teacher_prompt,
    build_candidate_views,
    build_candidates,
    canonicalize_action,
    compute_view_cost,
    construct_dpo_pairs,
    default_action_cost_prior,
    estimate_utility,
    generate_candidates,
    label_best_candidate,
    label_preference_pair,
    lightweight_structural_action_costs,
    normalize_teacher_distribution,
    reference_next_action_from_policy,
    score_candidates,
    teacher_distribution_to_dense,
    teacher_rationales_for_logging,
    teacher_top_actions,
    visual_token_action_costs,
)

__all__ = [
    "ViewEncoder",
    "VisionEncoder",
    "MiniLMTextEncoder",
    "DEFAULT_MINILM_MODEL_NAME",
    "DEFAULT_MINILM_CACHE_FOLDER",
    "EventWindowSummarizer",
    "GLOBAL_STATS_KEYS",
    "extract_global_stats",
    "PositionalEncoding",
    "ViewPlanner",
    "ViewRouter",
    "OfflineLabeler",
    "UtilityWeights",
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
    "MemCompilerTrainingFlow",
    "MemPrismTrainingFlow",
    "TeacherTrainingRecord",
    "TeacherActionScore",
    "build_action_conditioned_view_teacher_prompt",
    "build_mind2web_action_conditioned_view_teacher_prompt",
    "normalize_teacher_distribution",
    "teacher_distribution_to_dense",
    "teacher_top_actions",
    "teacher_rationales_for_logging",
    "CandidateView",
    "CandidateScore",
    "CandidateVerificationRecord",
    "build_candidate_views",
    "build_candidates",
    "score_candidates",
    "construct_dpo_pairs",
    "canonicalize_action",
    "action_match_score",
    "reference_next_action_from_policy",
    "generate_candidates",
    "compute_view_cost",
    "estimate_utility",
    "label_best_candidate",
    "label_preference_pair",
]
