# Copyright 2026 MemCompiler Team
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""View action space A_view = T x W x O x G.

MemPrism defines four relation types, three temporal ranges, four outcome
filters, and three granularities: 4 x 3 x 4 x 3 = 144 joint actions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum, auto
from itertools import product
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from agent_system.event_stream.event_stream import ScopeFilter
from agent_system.event_stream.events import OutcomeType


VIEW_ACTION_SCHEMA_VERSION = "memprism.view-action.v1"
CHECKPOINT_SCHEMA_VERSION = "memprism.checkpoint.v1"


class ViewType(Enum):
    """Canonical V3 view types.

    Legacy names are aliases so old records can still be read, but iteration
    and serialization expose only the four canonical V3 values.
    """

    TEMPORAL_TRACE = auto()
    ACTION_EFFECT = auto()
    ENTITY_STATE = auto()
    DEPENDENCY_CHAIN = auto()

    # Read-only compatibility aliases.
    TIMELINE = TEMPORAL_TRACE
    ACTION_OUTCOME = ACTION_EFFECT
    STATE_TABLE = ENTITY_STATE
    CAUSAL_CHAIN = DEPENDENCY_CHAIN
    DIFF = ENTITY_STATE

    def __str__(self) -> str:
        return self.name.lower()


class TimeWindow(Enum):
    """Time window w in {k1, k2, all}."""

    K1 = auto()
    K2 = auto()
    ALL = auto()

    @property
    def default_steps(self) -> Optional[int]:
        if self == TimeWindow.K1:
            return 6
        if self == TimeWindow.K2:
            return 10
        return None

    def __str__(self) -> str:
        return self.name.lower()


class EntityFilter(Enum):
    """Deprecated compatibility enum for render-stage entity hints."""

    NONE = auto()
    ACTIVE = auto()

    def __str__(self) -> str:
        return self.name.lower()


class OutcomeFilter(Enum):
    """Outcome filter c in {all, exception, state_update, no_observed_change}."""

    ALL = auto()
    EXCEPTION = auto()
    STATE_UPDATE = auto()
    NO_OBSERVED_CHANGE = auto()

    # Read-only compatibility aliases.
    FAILURE = EXCEPTION
    STATE_CHANGE = STATE_UPDATE
    SUCCESS = STATE_UPDATE
    NO_CHANGE = NO_OBSERVED_CHANGE

    def __str__(self) -> str:
        return self.name.lower()


class Granularity(Enum):
    """Compilation granularity G = {coarse, medium, fine}."""

    COARSE = auto()
    MEDIUM = auto()
    FINE = auto()

    def __str__(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class ViewScope:
    """Composable scope specification sigma = (w, c)."""

    time_window: TimeWindow = TimeWindow.ALL
    entity_filter: EntityFilter = EntityFilter.NONE
    outcome_filter: OutcomeFilter = OutcomeFilter.ALL
    active_entity: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.entity_filter, OutcomeFilter):
            object.__setattr__(self, "outcome_filter", self.entity_filter)
            object.__setattr__(self, "entity_filter", EntityFilter.NONE)

    def to_scope_filter(self) -> ScopeFilter:
        outcome_types: Optional[Set[OutcomeType]] = None
        if self.outcome_filter == OutcomeFilter.EXCEPTION:
            outcome_types = {OutcomeType.EXCEPTION}
        elif self.outcome_filter == OutcomeFilter.STATE_UPDATE:
            outcome_types = {OutcomeType.STATE_UPDATE}
        elif self.outcome_filter == OutcomeFilter.NO_OBSERVED_CHANGE:
            outcome_types = {OutcomeType.NO_OBSERVED_CHANGE}

        return ScopeFilter(
            time_window=self.time_window.default_steps,
            entity=None,
            outcome_types=outcome_types,
            has_delta=None,
        )

    def __str__(self) -> str:
        parts = [f"w={_TIME_WINDOW_TO_CANONICAL[self.time_window]}"]
        if self.outcome_filter != OutcomeFilter.ALL:
            parts.append(f"c={_OUTCOME_FILTER_TO_CANONICAL[self.outcome_filter]}")
        return "scope(" + ",".join(parts) + ")"


@dataclass(frozen=True)
class ViewAction:
    """A single view action a_view = (tau, sigma, gamma)."""

    view_type: ViewType
    scope: ViewScope = ViewScope()
    granularity: Granularity = Granularity.MEDIUM

    @property
    def action_index(self) -> int:
        return _ACTION_INDEX[_normalize_action(self)]

    def __str__(self) -> str:
        return f"{self.view_type.name}/{self.scope}/{self.granularity.name}"


def _build_all_actions() -> List[ViewAction]:
    actions: List[ViewAction] = []
    for vt in ViewType:
        for tw in TimeWindow:
            for of in OutcomeFilter:
                for gr in Granularity:
                    actions.append(
                        ViewAction(
                            view_type=vt,
                            scope=ViewScope(time_window=tw, outcome_filter=of),
                            granularity=gr,
                        )
                    )
    return actions


def _normalize_action(action: ViewAction) -> ViewAction:
    return ViewAction(
        action.view_type,
        ViewScope(
            time_window=action.scope.time_window,
            outcome_filter=action.scope.outcome_filter,
        ),
        action.granularity,
    )


ALL_VIEW_ACTIONS: List[ViewAction] = _build_all_actions()
_ACTION_INDEX: Dict[ViewAction, int] = {a: i for i, a in enumerate(ALL_VIEW_ACTIONS)}

assert len(ALL_VIEW_ACTIONS) == 144, f"Expected 144 view actions, got {len(ALL_VIEW_ACTIONS)}"


_VIEW_TYPE_TO_CANONICAL: Dict[ViewType, str] = {
    ViewType.TEMPORAL_TRACE: "TemporalTrace",
    ViewType.ACTION_EFFECT: "ActionEffect",
    ViewType.ENTITY_STATE: "EntityState",
    ViewType.DEPENDENCY_CHAIN: "DependencyChain",
}
_TIME_WINDOW_TO_CANONICAL: Dict[TimeWindow, str] = {
    TimeWindow.K1: "recent_short",
    TimeWindow.K2: "recent_long",
    TimeWindow.ALL: "all",
}
_OUTCOME_FILTER_TO_CANONICAL: Dict[OutcomeFilter, str] = {
    OutcomeFilter.ALL: "all",
    OutcomeFilter.EXCEPTION: "exception",
    OutcomeFilter.STATE_UPDATE: "state_update",
    OutcomeFilter.NO_OBSERVED_CHANGE: "no_observed_change",
}
_GRANULARITY_TO_CANONICAL: Dict[Granularity, str] = {
    Granularity.COARSE: "coarse",
    Granularity.MEDIUM: "medium",
    Granularity.FINE: "fine",
}

TAU_LABELS: List[str] = [_VIEW_TYPE_TO_CANONICAL[x] for x in ViewType]
WINDOW_LABELS: List[str] = [_TIME_WINDOW_TO_CANONICAL[x] for x in TimeWindow]
FILTER_LABELS: List[str] = [_OUTCOME_FILTER_TO_CANONICAL[x] for x in OutcomeFilter]
GAMMA_LABELS: List[str] = [_GRANULARITY_TO_CANONICAL[x] for x in Granularity]


def _canonical_key(value: Any) -> str:
    return str(value).strip().replace("-", "_").replace(" ", "_").lower()


def _reverse_map(mapping: Mapping[Any, str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for enum_value, label in mapping.items():
        out[_canonical_key(label)] = enum_value
        out[_canonical_key(getattr(enum_value, "name", label))] = enum_value
    return out


_VIEW_TYPE_FROM_CANONICAL = _reverse_map(_VIEW_TYPE_TO_CANONICAL)
_VIEW_TYPE_FROM_CANONICAL.update({
    "timeline": ViewType.TEMPORAL_TRACE,
    "temporaltrace": ViewType.TEMPORAL_TRACE,
    "temporal_trace": ViewType.TEMPORAL_TRACE,
    "actionoutcome": ViewType.ACTION_EFFECT,
    "action_outcome": ViewType.ACTION_EFFECT,
    "actioneffect": ViewType.ACTION_EFFECT,
    "action_effect": ViewType.ACTION_EFFECT,
    "statetable": ViewType.ENTITY_STATE,
    "state_table": ViewType.ENTITY_STATE,
    "entitystate": ViewType.ENTITY_STATE,
    "entity_state": ViewType.ENTITY_STATE,
    "diff": ViewType.ENTITY_STATE,
    "causalchain": ViewType.DEPENDENCY_CHAIN,
    "causal_chain": ViewType.DEPENDENCY_CHAIN,
    "dependencychain": ViewType.DEPENDENCY_CHAIN,
    "dependency_chain": ViewType.DEPENDENCY_CHAIN,
})

_TIME_WINDOW_FROM_CANONICAL = _reverse_map(_TIME_WINDOW_TO_CANONICAL)
_TIME_WINDOW_FROM_CANONICAL.update({
    "k1": TimeWindow.K1,
    "short": TimeWindow.K1,
    "recent_short": TimeWindow.K1,
    "k2": TimeWindow.K2,
    "long": TimeWindow.K2,
    "recent_long": TimeWindow.K2,
    "all": TimeWindow.ALL,
})

_OUTCOME_FILTER_FROM_CANONICAL = _reverse_map(_OUTCOME_FILTER_TO_CANONICAL)
_OUTCOME_FILTER_FROM_CANONICAL.update({
    "all": OutcomeFilter.ALL,
    "failure": OutcomeFilter.EXCEPTION,
    "failures": OutcomeFilter.EXCEPTION,
    "error": OutcomeFilter.EXCEPTION,
    "exception": OutcomeFilter.EXCEPTION,
    "exceptions": OutcomeFilter.EXCEPTION,
    "statechange": OutcomeFilter.STATE_UPDATE,
    "state_change": OutcomeFilter.STATE_UPDATE,
    "state_changes": OutcomeFilter.STATE_UPDATE,
    "stateupdate": OutcomeFilter.STATE_UPDATE,
    "state_update": OutcomeFilter.STATE_UPDATE,
    "success": OutcomeFilter.STATE_UPDATE,
    "successes": OutcomeFilter.STATE_UPDATE,
    "nochange": OutcomeFilter.NO_OBSERVED_CHANGE,
    "no_change": OutcomeFilter.NO_OBSERVED_CHANGE,
    "no_observed_change": OutcomeFilter.NO_OBSERVED_CHANGE,
    "unchanged": OutcomeFilter.NO_OBSERVED_CHANGE,
})
_GRANULARITY_FROM_CANONICAL = _reverse_map(_GRANULARITY_TO_CANONICAL)


def view_action_to_dict(action: ViewAction) -> Dict[str, str]:
    action = _normalize_action(action)
    return {
        "tau": _VIEW_TYPE_TO_CANONICAL[action.view_type],
        "window": _TIME_WINDOW_TO_CANONICAL[action.scope.time_window],
        "filter": _OUTCOME_FILTER_TO_CANONICAL[action.scope.outcome_filter],
        "gamma": _GRANULARITY_TO_CANONICAL[action.granularity],
    }


def view_action_key(action: ViewAction) -> Tuple[str, str, str, str]:
    data = view_action_to_dict(action)
    return data["tau"], data["window"], data["filter"], data["gamma"]


def get_action_space_fingerprint() -> str:
    """Return a stable hash of the ordered 144-action semantic contract."""
    payload = {
        "schema_version": VIEW_ACTION_SCHEMA_VERSION,
        "actions": [view_action_to_dict(action) for action in ALL_VIEW_ACTIONS],
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_action_space_metadata(
    checkpoint: Mapping[str, Any],
    source: str = "checkpoint",
) -> None:
    """Reject explicitly incompatible metadata while accepting legacy files."""
    schema_version = checkpoint.get("view_action_schema_version")
    if schema_version is not None and schema_version != VIEW_ACTION_SCHEMA_VERSION:
        raise ValueError(
            f"{source} uses view action schema {schema_version!r}; "
            f"expected {VIEW_ACTION_SCHEMA_VERSION!r}"
        )
    fingerprint = checkpoint.get("view_action_space_fingerprint")
    expected = get_action_space_fingerprint()
    if fingerprint is not None and fingerprint != expected:
        raise ValueError(
            f"{source} has an incompatible 144-action ordering: "
            f"{fingerprint!r} != {expected!r}"
        )


def _lookup_axis(raw_value: Any, axis_name: str, mapping: Mapping[str, Any]) -> Any:
    key = _canonical_key(raw_value)
    if key not in mapping:
        valid = ", ".join(sorted(mapping.keys()))
        raise ValueError(f"Unknown {axis_name} value {raw_value!r}; valid aliases include: {valid}")
    return mapping[key]


def view_action_from_dict(data: Mapping[str, Any]) -> ViewAction:
    if "a_view" in data and isinstance(data["a_view"], Mapping):
        data = data["a_view"]

    sigma = data.get("sigma", {}) if isinstance(data.get("sigma"), Mapping) else {}
    tau_raw = data.get("tau", data.get("view_type"))
    window_raw = data.get("window", data.get("time_window", sigma.get("window")))
    filter_raw = data.get("filter", data.get("outcome_filter", sigma.get("filter")))
    gamma_raw = data.get("gamma", data.get("granularity"))

    if tau_raw is None or window_raw is None or filter_raw is None or gamma_raw is None:
        raise ValueError(
            "View action dict must include tau/view_type, window/time_window, "
            "filter/outcome_filter, and gamma/granularity"
        )

    return ViewAction(
        view_type=_lookup_axis(tau_raw, "tau", _VIEW_TYPE_FROM_CANONICAL),
        scope=ViewScope(
            time_window=_lookup_axis(window_raw, "window", _TIME_WINDOW_FROM_CANONICAL),
            outcome_filter=_lookup_axis(filter_raw, "filter", _OUTCOME_FILTER_FROM_CANONICAL),
        ),
        granularity=_lookup_axis(gamma_raw, "gamma", _GRANULARITY_FROM_CANONICAL),
    )


def action_index_from_dict(data: Mapping[str, Any]) -> int:
    return view_action_from_dict(data).action_index


def get_action_space_description(include_legacy: bool = True) -> Dict[str, Any]:
    """Describe the ordered four-factor action space.

    ``include_legacy`` retains the historical nested ``sigma`` object for old
    callers. Canonical MemPrism outputs use the top-level ``window`` and
    ``filter`` factors.
    """
    description: Dict[str, Any] = {
        "schema_version": VIEW_ACTION_SCHEMA_VERSION,
        "fingerprint": get_action_space_fingerprint(),
        "tau": TAU_LABELS,
        "window": WINDOW_LABELS,
        "filter": FILTER_LABELS,
        "gamma": GAMMA_LABELS,
        "num_actions": len(ALL_VIEW_ACTIONS),
        "actions": [view_action_to_dict(a) for a in ALL_VIEW_ACTIONS],
    }
    if include_legacy:
        description["sigma"] = {
            "window": WINDOW_LABELS,
            "filter": FILTER_LABELS,
        }
    return description


def get_action_by_index(index: int) -> ViewAction:
    return ALL_VIEW_ACTIONS[index]


def get_view_type_actions(view_type: ViewType) -> List[ViewAction]:
    return [a for a in ALL_VIEW_ACTIONS if a.view_type == view_type]


def get_num_view_types() -> int:
    return len(ViewType)


def get_num_granularities() -> int:
    return len(Granularity)


def get_action_space_size() -> int:
    return len(ALL_VIEW_ACTIONS)


def encode_view_type(view_type: ViewType) -> int:
    return list(ViewType).index(view_type)


def encode_time_window(time_window: TimeWindow) -> int:
    return list(TimeWindow).index(time_window)


def encode_entity_filter(entity_filter: EntityFilter) -> int:
    return list(EntityFilter).index(entity_filter)


def encode_outcome_filter(outcome_filter: OutcomeFilter) -> int:
    return list(OutcomeFilter).index(outcome_filter)


def encode_granularity(granularity: Granularity) -> int:
    return list(Granularity).index(granularity)


def decode_view_type(index: int) -> ViewType:
    return list(ViewType)[index]


def decode_time_window(index: int) -> TimeWindow:
    return list(TimeWindow)[index]


def decode_entity_filter(index: int) -> EntityFilter:
    return list(EntityFilter)[index]


def decode_outcome_filter(index: int) -> OutcomeFilter:
    return list(OutcomeFilter)[index]


def decode_granularity(index: int) -> Granularity:
    return list(Granularity)[index]


_SCOPE_OPTIONS: List[tuple] = list(product(TimeWindow, OutcomeFilter))
_SCOPE_TO_INDEX: Dict[tuple, int] = {s: i for i, s in enumerate(_SCOPE_OPTIONS)}
_INDEX_TO_SCOPE: Dict[int, tuple] = {i: s for s, i in _SCOPE_TO_INDEX.items()}


def encode_scope(view_scope: ViewScope) -> int:
    return _SCOPE_TO_INDEX[(view_scope.time_window, view_scope.outcome_filter)]


def decode_scope(index: int, active_entity: Optional[str] = None) -> ViewScope:
    tw, of = _INDEX_TO_SCOPE[index]
    return ViewScope(
        time_window=tw,
        entity_filter=EntityFilter.NONE,
        outcome_filter=of,
        active_entity=active_entity,
    )


def get_num_scope_classes() -> int:
    return len(_SCOPE_OPTIONS)


@dataclass
class CandidateConfig:
    """Configuration for candidate view action generation."""

    k: int = 32
    n_view_types: int = 4
    n_time_windows: int = 3
    n_entity_filters: int = 1
    n_outcome_filters: int = 4
    n_granularities: int = 3
    lambda_cost: float = 0.01
    alpha_step: float = 0.5
    beta_rollout: float = 0.5
