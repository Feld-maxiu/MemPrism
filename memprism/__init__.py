"""MemPrism: task-conditioned relational memory views for long-horizon agents."""

from . import adapter, composer, recorder, render, router
from .agent import MemPrismAgent, MemPrismState
from .composer import Composer, RelationalViewComposer
from .recorder import (
    EventStream,
    OutcomeType,
    PhiExtractor,
    RawEvent,
    StateDiff,
    StructuredEvent,
)
from .render import OpticalViewRenderer, Render
from .router import (
    ALL_VIEW_ACTIONS,
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewEncoder,
    ViewRouter,
    ViewScope,
    ViewType,
)
from .version import __version__

__all__ = [
    "ALL_VIEW_ACTIONS",
    "Composer",
    "EventStream",
    "Granularity",
    "MemPrismAgent",
    "MemPrismState",
    "OpticalViewRenderer",
    "OutcomeFilter",
    "OutcomeType",
    "PhiExtractor",
    "RawEvent",
    "RelationalViewComposer",
    "Render",
    "StateDiff",
    "StructuredEvent",
    "TimeWindow",
    "ViewAction",
    "ViewEncoder",
    "ViewRouter",
    "ViewScope",
    "ViewType",
    "__version__",
    "adapter",
    "composer",
    "recorder",
    "render",
    "router",
]
