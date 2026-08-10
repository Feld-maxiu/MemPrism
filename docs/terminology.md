# MemPrism terminology and compatibility contract

This document is the naming source of truth for the open-source implementation
of **MemPrism: Task-Conditioned Relational Memory Views for Long-Horizon
Agents**.

## System modules

| Paper term | Responsibility | Canonical Python API | Legacy compatibility |
| --- | --- | --- | --- |
| Recorder | Preserve raw and structured interaction events in one event stream | `memprism.recorder.EventStream`, `PhiExtractor` | `agent_system.event_stream`, `EventAnnotator` |
| Router | Select one joint relational-view action for the current decision | `memprism.router.ViewRouter` | `ViewPlanner`, planner-named checkpoint keys and flags |
| Composer | Select evidence and build a relation-specific intermediate structure | `memprism.composer.Composer` | `OpticCompiler.compose()` and extractor modules |
| Render | Deterministically render the intermediate structure as optical working memory | `memprism.render.Render` | renderer modules and `OpticCompiler.compile()` |
| Adapter | Train the Router with action-conditioned supervision and, where implemented, grouped GRPO | `memprism.adapter` | `agent_system.view_planner.training` |

## Joint view action

A view action has four factors:

```text
(tau, window, filter, gamma)
```

| Factor | Meaning | Canonical values |
| --- | --- | --- |
| `tau` | relation type | `TemporalTrace`, `ActionEffect`, `EntityState`, `DependencyChain` |
| `window` | temporal evidence range | `recent_short` (6), `recent_long` (10), `all` |
| `filter` | outcome condition | `all`, `exception`, `state_update`, `no_observed_change` |
| `gamma` | rendering granularity | `coarse`, `medium`, `fine` |

The ordered Cartesian product contains 144 actions. Its schema is
`memprism.view-action.v1`; the ordered action-space fingerprint is
`58fcb31c85aa80d8656ee32cfadbf387d1c682e38a18ce59c66005f33483280e`.
The order is a checkpoint contract and must not change.

New JSON uses top-level `tau`, `window`, `filter`, and `gamma`. Readers continue
to accept the historical combined `sigma` scope and these legacy view names:

- `Timeline` → `TemporalTrace`
- `ActionOutcome` → `ActionEffect`
- `StateTable` / `Diff` → `EntityState`
- `CausalChain` → `DependencyChain`

`DependencyChain` is a local heuristic dependency trace, not a verified causal
graph.

## Compatibility policy

The first MemPrism release preserves:

- `agent_system.*` imports;
- `MemCompilerAgent`, `MemCompilerVLMPlanner`,
  `SamplingMemCompilerVLMPlanner`, and `MemCompilerTrainingFlow`;
- `OpticCompiler` and `ViewPlanner`;
- planner-named checkpoint state-dict keys;
- the existing ALFWorld and ALFRED launcher filenames and CLI/environment
  variables documented in the ALFWorld and ALFRED sections of `README.md`.

Canonical code and documentation should use MemPrism names. Legacy names are
allowed only in compatibility shims, migration notes, old artifact readers, and
upstream provenance.
