"""End-to-end MemPrism agent facade."""

from agent_system.memcompiler_agent import MemCompilerAgent, MemCompilerState


class MemPrismAgent(MemCompilerAgent):
    """Canonical public agent for the Recorder→Router→Composer→Render loop."""


MemPrismState = MemCompilerState

__all__ = ["MemPrismAgent", "MemPrismState"]
