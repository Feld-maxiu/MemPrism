# MemPrism

**Task-Conditioned Relational Memory Views for Long-Horizon Agents**

MemPrism addresses **post-retrieval representation mismatch**: an agent may
have the right historical evidence but still fail because that evidence is not
organized around the relation needed by the current decision. MemPrism keeps
interaction facts in one persistent event stream and constructs a temporary,
task-conditioned relational working-memory view at every step.

## Method

```text
executed action + environment feedback
                  |
                  v
       Recorder: EventStream + Phi
                  |
                  v
 Router: choose (tau, window, filter, gamma)
                  |
                  v
 Composer: build a relational structure
                  |
                  v
 Render: deterministic optical working memory
                  |
                  v
          frozen task policy

 Adapter (training only): action-conditioned SFT / grouped GRPO
```

The Router selects one of 144 joint actions:

- relation type (`tau`): `TemporalTrace`, `ActionEffect`, `EntityState`, or
  `DependencyChain`;
- temporal range (`window`): last 6 events, last 10 events, or all events;
- outcome condition (`filter`): all, exception, state update, or no observed
  change;
- rendering granularity (`gamma`): coarse, medium, or fine.

The action order is a checkpoint contract. Existing MemCompiler-era
checkpoints and scripts remain supported through compatibility aliases.

## Public Python API

```python
from memprism import (
    Composer, EventStream, Granularity, OutcomeType, RawEvent, Render,
    StateDiff, StructuredEvent, TimeWindow, ViewAction, ViewScope, ViewType,
)

stream = EventStream()
raw = RawEvent(
    o_t="drawer is closed",
    a_t="open drawer",
    y_t="drawer is open",
    m_t={"step_idx": 0},
)
event = StructuredEvent(
    time=0,
    entity="drawer",
    act_type="open",
    outcome_type=OutcomeType.STATE_UPDATE,
    delta_s=[StateDiff("drawer", new_value="open")],
)
stream.append(raw, event)

action = ViewAction(
    ViewType.ENTITY_STATE,
    ViewScope(TimeWindow.ALL),
    Granularity.MEDIUM,
)
structure = Composer().compose(stream, action)
image = Render().render(structure)
image.save("memprism_view.png")
```

The paper-aligned modules are `memprism.recorder`, `memprism.router`,
`memprism.composer`, `memprism.render`, and `memprism.adapter`. See
[`docs/terminology.md`](docs/terminology.md) for the complete naming and
compatibility contract.

## Supported benchmark paths

| Benchmark | Interaction | Current checked-in training/evaluation path |
| --- | --- | --- |
| ALFWorld | online text embodied environment | supervised initialization + grouped GRPO + online rollout evaluation |
| ALFRED / EB-ALFRED | online RGB/text simulator | official ALFRED grouped GRPO + EB-ALFRED evaluation |
| Mind2Web | teacher-forced offline web replay | action-conditioned supervised Router training + replay evaluation |

Reproduction guides:

- [`README_ALFWORLD.md`](README_ALFWORLD.md)
- [`README_ALFRED.md`](README_ALFRED.md)
- [`README_MIND2WEB.md`](README_MIND2WEB.md)

The ALFWorld and ALFRED guides are compatibility contracts: their existing
commands continue to launch the same underlying training/evaluation code and
load the same checkpoint format after the MemPrism rename.

## Router initialization checkpoints

Every benchmark starts from a D1 (SFT) Router checkpoint distilled from a
strong view teacher. Each guide documents the full D1 pipeline, so you can
build that checkpoint yourself.

Two caveats apply if you do. The teacher distribution depends on which
reference policy and view teacher you call and on how they decode, and those
APIs change over time, so a different or updated teacher, endpoint,
temperature, or top-k will shift the labels and may not reproduce the reported
numbers. Distillation is also the expensive part of this repository, because it
issues one teacher call per labeled decision point across the training split.

We therefore publish the D1 checkpoints used for our results, so the GRPO and
evaluation stages can be reproduced without paying for distillation. That
release is still in progress and the download links are not yet available here.

## Installation

The full repository inherits substantial veRL/verl-agent/AgentOCR dependencies.
Benchmark-specific guides provide the tested environments. For the lightweight
MemPrism API and CPU tests, install the project in an environment with a
compatible PyTorch build:

```bash
python -m pip install -e .
python -c "import memprism; print(memprism.__version__)"
```

ALFRED intentionally uses separate simulator and model-server environments;
do not merge their dependency stacks. Follow `README_ALFRED.md`.

## Canonical and legacy entry points

Canonical wrappers:

```text
scripts/train_memprism_router.py
scripts/train_grpo_router_alfworld.py
scripts/train_grpo_router_alfred.py
scripts/evaluate_memprism_router_alfworld.py
scripts/evaluate_memprism_router_mind2web.py
scripts/run_grpo_router_alfworld.sh
scripts/run_eb_alfred_memprism_router.sh
```

The pre-rename filenames, `agent_system.*` imports, `MemCompiler*` class names,
`OpticCompiler`, `ViewPlanner`, planner-named CLI flags, and `MEMCOMPILER_*`
environment variables remain available for existing experiments. New code
should use the MemPrism API and Router terminology.

## Verification

Core contracts include:

- all 144 action indices preserve their historical semantics;
- old action dictionaries are readable and serialize back to canonical
  `tau/window/filter/gamma` records;
- legacy checkpoints load without metadata migration;
- new checkpoints record the action-space schema and fingerprint;
- old and canonical composition/render paths are pixel-equivalent;
- old and canonical ALFWorld/ALFRED launch commands delegate to the same
  implementations.

Run the focused suite after installing test dependencies:

```bash
python -m pytest -q \
  tests/test_memprism_contract.py \
  tests/test_view_compiler.py \
  tests/test_view_planner.py \
  tests/test_rmr.py

bash -n scripts/alfred/*.sh \
  scripts/run_eb_alfred_memcompiler_planner.sh \
  scripts/run_eb_alfred_memprism_router.sh \
  scripts/run_grpo_planner_alfworld.sh \
  scripts/run_grpo_router_alfworld.sh
```

## Open-source hygiene

Do not commit model weights, checkpoints, datasets, run directories, W&B data,
machine-specific paths, or secrets.

## Acknowledgements and license

MemPrism was developed from
[AgentOCR](https://github.com/langfengQ/AgentOCR), which builds on
[verl-agent](https://github.com/langfengQ/verl-agent) and
[veRL](https://github.com/volcengine/verl). The benchmark paths also use
ALFWorld, ALFRED, EmbodiedBench, Mind2Web, AI2-THOR, Qwen, SGLang, vLLM, and
Sentence Transformers. Their licenses and model/data terms remain applicable.

This repository is distributed under the Apache License 2.0. See `LICENSE` and
`Notice.txt`.
