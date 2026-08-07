"""Recorder: persistent event memory and Phi event extraction."""

from agent_system.event_stream import (
    EntityBBox,
    EventAnnotator,
    EventStream,
    OutcomeType,
    RawEvent,
    ScopeFilter,
    StateDiff,
    StructuredEvent,
    annotate_batch,
)


class PhiExtractor(EventAnnotator):
    """Canonical MemPrism name for the structured event extractor Phi."""


__all__ = [
    "EntityBBox",
    "EventStream",
    "OutcomeType",
    "PhiExtractor",
    "RawEvent",
    "ScopeFilter",
    "StateDiff",
    "StructuredEvent",
    "annotate_batch",
]
