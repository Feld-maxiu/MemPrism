"""Render: deterministic optical working-memory rendering."""

from typing import Any, Optional, Union

from PIL import Image

from agent_system.view_compiler.extractors.base import IntermediateStruct
from agent_system.view_compiler.renderers import (
    ActionEffectRenderer,
    BaseRenderer,
    DependencyChainRenderer,
    EntityStateRenderer,
    TemporalTraceRenderer,
)
from agent_system.view_compiler.view_types import ViewType


_RENDERERS = {
    ViewType.TEMPORAL_TRACE: TemporalTraceRenderer(),
    ViewType.ACTION_EFFECT: ActionEffectRenderer(),
    ViewType.ENTITY_STATE: EntityStateRenderer(),
    ViewType.DEPENDENCY_CHAIN: DependencyChainRenderer(),
}

_VIEW_TYPE_BY_KEY = {
    "temporaltrace": ViewType.TEMPORAL_TRACE,
    "temporal_trace": ViewType.TEMPORAL_TRACE,
    "actioneffect": ViewType.ACTION_EFFECT,
    "action_effect": ViewType.ACTION_EFFECT,
    "entitystate": ViewType.ENTITY_STATE,
    "entity_state": ViewType.ENTITY_STATE,
    "dependencychain": ViewType.DEPENDENCY_CHAIN,
    "dependency_chain": ViewType.DEPENDENCY_CHAIN,
}


class OpticalViewRenderer:
    """Dispatch an intermediate relation structure to its fixed renderer."""

    def render(
        self,
        data: IntermediateStruct,
        view_type: Optional[Union[ViewType, str]] = None,
    ) -> Image.Image:
        resolved = self._resolve_view_type(view_type or data.view_type)
        return _RENDERERS[resolved].render(data)

    @staticmethod
    def _resolve_view_type(value: Any) -> ViewType:
        if isinstance(value, ViewType):
            return value
        key = str(value).strip().replace("-", "_").replace(" ", "_").lower()
        compact = key.replace("_", "")
        resolved = _VIEW_TYPE_BY_KEY.get(key) or _VIEW_TYPE_BY_KEY.get(compact)
        if resolved is None:
            raise ValueError(f"Unknown MemPrism relation view type: {value!r}")
        return resolved


Render = OpticalViewRenderer

__all__ = [
    "ActionEffectRenderer",
    "BaseRenderer",
    "DependencyChainRenderer",
    "EntityStateRenderer",
    "OpticalViewRenderer",
    "Render",
    "TemporalTraceRenderer",
]
