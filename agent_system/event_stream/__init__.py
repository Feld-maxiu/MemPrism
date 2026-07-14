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
MemCompiler Event Stream Formalization (Section 2.2)
=====================================================

The event stream E = {e_1, e_2, ..., e_T} is the sole source of truth for agent
interaction history.  It maintains atomic events in time order without
pre-imposing any relational structure.

Quick start::

    from agent_system.event_stream import (
        RawEvent, StructuredEvent, EventStream, EventAnnotator,
        ScopeFilter, ActionType, OutcomeType,
    )

    stream = EventStream(batch_size=4)
    annotator = EventAnnotator()

    # Store a step (compatible with existing memory API)
    stream.store({
        "o_t": [obs0, obs1, obs2, obs3],
        "a_t": [act0, act1, act2, act3],
        "y_t": [res0, res1, res2, res3],
    }, annotator=annotator)

    # Filter by scope
    scope = ScopeFilter(time_window=10, outcome_types={OutcomeType.EXCEPTION})
    filtered = scope.apply(stream, env_idx=0)
"""

from .events import (
    EntityBBox,
    OutcomeType,
    RawEvent,
    StateDiff,
    StructuredEvent,
)
from .event_stream import (
    EventStream,
    ScopeFilter,
)
from .annotator import (
    EventAnnotator,
    annotate_batch,
)

__all__ = [
    # Events
    "EntityBBox",
    "RawEvent",
    "StructuredEvent",
    "StateDiff",
    "OutcomeType",
    # Stream
    "EventStream",
    "ScopeFilter",
    # Annotator
    "EventAnnotator",
    "annotate_batch",
]
