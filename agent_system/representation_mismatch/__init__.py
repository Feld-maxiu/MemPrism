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
Representation mismatch diagnostics  (Section 2.7)

RMR: Representation Mismatch Rate decomposing errors into three orthogonal
axes (view-type, scope, granularity).
"""

from .metrics import (
    RMRResult,
    compare_actions,
    compute_rmr,
    compute_axis_accuracies,
)
from .attribution import (
    MismatchCategory,
    AttributedStep,
    attribute_step,
    attribute_rollout,
    summarize_attributions,
    get_mismatch_rate,
)

__all__ = [
    # Metrics
    "RMRResult",
    "compare_actions",
    "compute_rmr",
    "compute_axis_accuracies",
    # Attribution
    "MismatchCategory",
    "AttributedStep",
    "attribute_step",
    "attribute_rollout",
    "summarize_attributions",
    "get_mismatch_rate",
]
