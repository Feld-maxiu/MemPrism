"""Composer: construct task-conditioned relational views from event history."""

from typing import Optional

from agent_system.event_stream.event_stream import EventStream
from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_compiler.extractors import (
    ActionEffectExtractor,
    BaseExtractor,
    DependencyChainExtractor,
    EntityStateExtractor,
    IntermediateStruct,
    TemporalTraceExtractor,
)
from agent_system.view_compiler.view_types import (
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewScope,
    ViewType,
)


class RelationalViewComposer:
    """Paper-aligned facade over MemPrism's existing composition pipeline."""

    def __init__(self, model_fn=None):
        self._pipeline = OpticCompiler(model_fn=model_fn)

    def compose(
        self,
        stream: EventStream,
        view_action: ViewAction,
        env_idx: int = 0,
        observation: Optional[str] = None,
        task_goal: Optional[str] = None,
    ) -> IntermediateStruct:
        return self._pipeline.compose(
            stream=stream,
            view_action=view_action,
            env_idx=env_idx,
            observation=observation,
            task_goal=task_goal,
        )

    @property
    def refiner(self):
        return self._pipeline.refiner


Composer = RelationalViewComposer

__all__ = [
    "ActionEffectExtractor",
    "BaseExtractor",
    "Composer",
    "DependencyChainExtractor",
    "EntityStateExtractor",
    "Granularity",
    "IntermediateStruct",
    "OutcomeFilter",
    "RelationalViewComposer",
    "TemporalTraceExtractor",
    "TimeWindow",
    "ViewAction",
    "ViewScope",
    "ViewType",
]
