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
MemPrism Composer and Render compatibility package

Quick start::

    from agent_system.view_compiler import (
        OpticCompiler, ViewAction, ViewType, ViewScope,
        TimeWindow, OutcomeFilter, Granularity,
    )
    from agent_system.event_stream import EventStream, EventAnnotator

    stream = EventStream(batch_size=1)
    annotator = EventAnnotator()

    # ... record events ...

    compiler = OpticCompiler()  # no model = pass-through refiner

    va = ViewAction(
        view_type=ViewType.TEMPORAL_TRACE,
        scope=ViewScope(TimeWindow.K1, outcome_filter=OutcomeFilter.ALL),
        granularity=Granularity.MEDIUM,
    )

    image = compiler.compile(stream, va, env_idx=0)
    image.save("temporal_trace_view.png")
"""

from .view_types import (
    ViewType,
    TimeWindow,
    EntityFilter,
    OutcomeFilter,
    Granularity,
    ViewScope,
    ViewAction,
    CandidateConfig,
    ALL_VIEW_ACTIONS,
    CHECKPOINT_SCHEMA_VERSION,
    VIEW_ACTION_SCHEMA_VERSION,
    get_action_by_index,
    get_action_space_fingerprint,
    validate_action_space_metadata,
    get_view_type_actions,
    get_action_space_size,
    encode_view_type,
    encode_time_window,
    encode_entity_filter,
    encode_outcome_filter,
    encode_granularity,
    encode_scope,
    decode_view_type,
    decode_time_window,
    decode_entity_filter,
    decode_outcome_filter,
    decode_granularity,
    decode_scope,
    get_num_view_types,
    get_num_granularities,
    get_num_scope_classes,
)
from .compiler import OpticCompiler
from .refiner import EventRefiner
from .extractors import (
    BaseExtractor,
    IntermediateStruct,
    TemporalTraceExtractor,
    ActionEffectExtractor,
    EntityStateExtractor,
    DependencyChainExtractor,
)
from .renderers import (
    BaseRenderer,
    TemporalTraceRenderer,
    ActionEffectRenderer,
    EntityStateRenderer,
    DependencyChainRenderer,
)

__all__ = [
    # View types & action space
    "ViewType",
    "TimeWindow",
    "EntityFilter",
    "OutcomeFilter",
    "Granularity",
    "ViewScope",
    "ViewAction",
    "CandidateConfig",
    "ALL_VIEW_ACTIONS",
    "CHECKPOINT_SCHEMA_VERSION",
    "VIEW_ACTION_SCHEMA_VERSION",
    "get_action_by_index",
    "get_action_space_fingerprint",
    "validate_action_space_metadata",
    "get_view_type_actions",
    "get_action_space_size",
    "encode_view_type",
    "encode_time_window",
    "encode_entity_filter",
    "encode_outcome_filter",
    "encode_granularity",
    "encode_scope",
    "decode_view_type",
    "decode_time_window",
    "decode_entity_filter",
    "decode_outcome_filter",
    "decode_granularity",
    "decode_scope",
    "get_num_view_types",
    "get_num_granularities",
    "get_num_scope_classes",
    # Compiler
    "OpticCompiler",
    "EventRefiner",
    # Extractors
    "BaseExtractor",
    "IntermediateStruct",
    "TemporalTraceExtractor",
    "ActionEffectExtractor",
    "EntityStateExtractor",
    "DependencyChainExtractor",
    "TemporalTraceRenderer",
    "ActionEffectRenderer",
    "EntityStateRenderer",
    "DependencyChainRenderer",
    # Renderers
    "BaseRenderer",
]
