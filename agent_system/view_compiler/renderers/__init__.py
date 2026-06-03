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

"""Optical rendering module R for the four V3 view types."""

from .base import BaseRenderer, _get_font
from .layout_primitives import (
    draw_table,
    draw_two_column_cards,
    draw_arrow_chain,
    draw_diff_rows,
)
from .timeline_renderer import TemporalTraceRenderer
from .state_table_renderer import EntityStateRenderer
from .action_outcome_renderer import ActionEffectRenderer
from .causal_chain_renderer import DependencyChainRenderer

__all__ = [
    # Base
    "BaseRenderer",
    # Primitives
    "draw_table",
    "draw_two_column_cards",
    "draw_arrow_chain",
    "draw_diff_rows",
    # Renderers
    "TemporalTraceRenderer",
    "ActionEffectRenderer",
    "EntityStateRenderer",
    "DependencyChainRenderer",
]
