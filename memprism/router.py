"""Router: decision-conditioned routing over 144 relational view actions."""

from agent_system.view_compiler.view_types import (
    ALL_VIEW_ACTIONS,
    FILTER_LABELS,
    GAMMA_LABELS,
    TAU_LABELS,
    WINDOW_LABELS,
    Granularity,
    OutcomeFilter,
    TimeWindow,
    ViewAction,
    ViewScope,
    ViewType,
    VIEW_ACTION_SCHEMA_VERSION,
    action_index_from_dict,
    get_action_by_index,
    get_action_space_description as _get_action_space_description,
    get_action_space_fingerprint,
    get_action_space_size,
    view_action_from_dict,
    view_action_key,
    view_action_to_dict,
)
from agent_system.view_planner.encoder import (
    DEFAULT_MINILM_CACHE_FOLDER,
    DEFAULT_MINILM_MODEL_NAME,
    EventWindowSummarizer,
    GLOBAL_STATS_KEYS,
    MiniLMTextEncoder,
    ViewEncoder,
    VisionEncoder,
    extract_global_stats,
)
from agent_system.view_planner.planner import ViewPlanner

# Keep the implementation class unchanged so checkpoint/state-dict contracts stay
# stable while public code uses the paper's Router terminology.
ViewRouter = ViewPlanner


def get_action_space_description(include_legacy: bool = False):
    """Return the canonical four-factor MemPrism action-space schema."""
    return _get_action_space_description(include_legacy=include_legacy)


__all__ = [
    "ALL_VIEW_ACTIONS",
    "DEFAULT_MINILM_CACHE_FOLDER",
    "DEFAULT_MINILM_MODEL_NAME",
    "EventWindowSummarizer",
    "FILTER_LABELS",
    "GAMMA_LABELS",
    "GLOBAL_STATS_KEYS",
    "Granularity",
    "MiniLMTextEncoder",
    "OutcomeFilter",
    "TAU_LABELS",
    "TimeWindow",
    "ViewAction",
    "ViewEncoder",
    "ViewRouter",
    "ViewScope",
    "ViewType",
    "VIEW_ACTION_SCHEMA_VERSION",
    "VisionEncoder",
    "WINDOW_LABELS",
    "action_index_from_dict",
    "extract_global_stats",
    "get_action_by_index",
    "get_action_space_description",
    "get_action_space_fingerprint",
    "get_action_space_size",
    "view_action_from_dict",
    "view_action_key",
    "view_action_to_dict",
]
