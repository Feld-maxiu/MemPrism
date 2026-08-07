# MemPrism

MemPrism constructs task-conditioned relational working-memory views for a
frozen task policy. This README documents the public **ALFRED training** and
**EB-ALFRED evaluation** pipeline.

The command blocks in this guide remain backward compatible with the released
pre-rename pipeline: legacy `MEMCOMPILER_*`, planner-named flags, and launcher
filenames map to the same implementations and checkpoint format. Canonical
configuration may instead use `MEMPRISM_ROOT`, `MEMPRISM_PY`, and
`ROUTER_CHECKPOINT`.

## Method at a glance

```text
ALFRED action + synchronized RGB/text feedback
                         |
                         v
       Recorder: RawEvent -> Phi -> EventStream
                         |
                         v
        Router: select 1 of 144 joint actions
                         |
                         v
       Composer: build the relational structure
                         |
                         v
       Render: deterministic optical working memory
                         |
                         v
              frozen task VLM -> action

       Adapter (training only): SFT / grouped GRPO
```

The released ALFRED configuration uses:

- **Qwen2.5-VL-7B-Instruct** as the task policy;
- **Qwen3.5-2B** as the two-stage event annotator, Phi;
- **all-MiniLM-L6-v2** for Router text features;
- a 144-action view space:
  `4 view types x 3 time windows x 4 outcome filters x 3 granularities`.

The four view types are `TemporalTrace`, `ActionEffect`, `EntityState`, and
`DependencyChain`. Rendering is deliberately deterministic:

- TemporalTrace and DependencyChain show changes as
  `changes: key->new value`, without entity names or old values in that field.
- EntityState groups history by entity and shows
  `key: value(step a)->value(step b)->value(step c)`.
- An explicit environment failure marks the event as an exception and forces
  an empty delta. A visually unchanged but successful action is not treated as
  a failure.

Phi is called twice per event. Stage 1 extracts semantic fields and sparse
`{"key": ..., "new_value": ...}` deltas. Stage 2 receives only validated,
event-related entity candidates and predicts their boxes in the current RGB
frame. This separation prevents free-form visual detections from changing the
semantic event.

## Repository layout

```text
agent_system/
  environments/env_package/eb_alfred/  EB-ALFRED planner and evaluator
  event_stream/                         raw/structured events and Phi
  view_compiler/                        extractors and optical renderers
  view_planner/                         144-action view policy and training
configs/alfred/
  paper.env.example                     paths and paper configuration
  artifacts.example.json                model/checkpoint provenance
requirements/
  alfred-sim.txt                        tested simulator overlay
  alfred-server.txt                     tested SGLang server overlay
scripts/alfred/
  doctor.sh                             preflight checks
  smoke_test.sh                         one-task evaluation
  evaluate.sh                           full EB-ALFRED evaluation
  train_grpo.sh                         official ALFRED GRPO
third_party/embodiedbench/
  setup.sh                              pinned checkout + patch installer
  alfred_sync.patch                     required simulator/evaluator fixes
```

## Benchmarks and data

Two related datasets are used for different purposes:

| Purpose | Source | Split used here |
| --- | --- | --- |
| GRPO training | official ALFRED repository | `train`, 21,023 annotations |
| evaluation | EmbodiedBench EB-ALFRED | `base`, `common_sense`, `complex_instruction`; 50 tasks each |

The training path needs only ALFRED trajectory JSON files, not the 17 GB
ResNet feature archive. The evaluation reported by this repository is the
150-task EB-ALFRED benchmark; it is not an ALFRED leaderboard submission.

## Pinned external code

For the reference pipeline, use:

| Component | Revision |
| --- | --- |
| EmbodiedBench | `9be4e980e9cd6bcb38373cd4aab7c32724bdd401` plus `third_party/embodiedbench/alfred_sync.patch` |
| official ALFRED | `f91f4c0c96c7a29f33d0557f86b0a21035379b3b` |
| task model | `Qwen/Qwen2.5-VL-7B-Instruct` |
| Phi model | `Qwen/Qwen3.5-2B` |
| Router text model | `sentence-transformers/all-MiniLM-L6-v2` |

The EmbodiedBench patch is required. It supplies post-action RGB/metadata
synchronization, stale-`find` frame refresh, corresponding-frame image saves,
independent X screens, forced no-op rendering, and bounded `find`/`put`
attempts. The installer refuses to change a dirty checkout.

## Requirements

The reference system was tested on Linux with 8 H200 GPUs and NVIDIA driver
580.126.20. Full evaluation and the paper GRPO configuration assume eight
independent X screens. Smaller runs can use one worker and one screen.

Two Python environments are intentional because AI2-THOR 2.1.0 requires an
older simulator stack than current SGLang:

| Environment | Tested core versions | Role |
| --- | --- | --- |
| simulator | Python 3.9.20, Torch 2.4.0, AI2-THOR 2.1.0, NumPy 1.26.4, Transformers 4.57.6 | Unity, rollout workers, Router update |
| server | Python 3.12, Torch 2.11.0, SGLang 0.5.14, Transformers 5.8.1 | Qwen OpenAI-compatible endpoints |

Do not install ALFRED's historical Torch 1.1 requirements into the simulator
environment.

The Unity wrapper also requires Xorg and the exact Ubuntu Mono font path used by
EmbodiedBench:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  xserver-xorg-core x11-utils fonts-ubuntu
```

Without `Xorg`, `startx.py` cannot create the NVIDIA displays. Without
`fonts-ubuntu`, `thor_connector.py` fails after Unity starts because it loads
`/usr/share/fonts/truetype/ubuntu/UbuntuMono-B.ttf` directly.

## Installation

### 1. Clone and pin the three repositories

Clone this repository, enter it, and define its root:

```bash
export MEMCOMPILER_ROOT=$(pwd)
export EMBODIEDBENCH_ROOT=$(dirname "$MEMCOMPILER_ROOT")/EmbodiedBench
export ALFRED_ROOT=$(dirname "$MEMCOMPILER_ROOT")/alfred
```

Create the pinned and patched EmbodiedBench checkout:

```bash
bash third_party/embodiedbench/setup.sh "$EMBODIEDBENCH_ROOT"
```

Clone official ALFRED and download the JSON-only training data:

```bash
git clone https://github.com/askforalfred/alfred.git "$ALFRED_ROOT"
git -C "$ALFRED_ROOT" checkout f91f4c0c96c7a29f33d0557f86b0a21035379b3b
(
  cd "$ALFRED_ROOT/data"
  bash download_data.sh json
)
```

Download EB-ALFRED for evaluation:

```bash
git lfs install
git clone https://huggingface.co/datasets/EmbodiedBench/EB-ALFRED \
  "$EMBODIEDBENCH_ROOT/EB-ALFRED"
mv "$EMBODIEDBENCH_ROOT/EB-ALFRED" \
  "$EMBODIEDBENCH_ROOT/embodiedbench/envs/eb_alfred/data/json_2.1.0"
```

### 2. Create the simulator environment

EmbodiedBench provides the base Python 3.9 environment:

```bash
conda env create -f "$EMBODIEDBENCH_ROOT/conda_envs/environment.yaml"
conda run -n embench python -m pip install -e "$EMBODIEDBENCH_ROOT"
conda run -n embench python -m pip install \
  -r "$MEMCOMPILER_ROOT/requirements/alfred-sim.txt"
```

The launchers add both repositories to `PYTHONPATH`, so installing
MemPrism's inherited full veRL dependency set is not required for ALFRED
rollouts.

Pre-download the 390 MB AI2-THOR 2.1.0 Unity build before starting a multi-GPU
run. AI2-THOR verifies the archive against the checksum embedded in its package
and stores it under `~/.ai2thor/releases`:

```bash
conda run -n embench python - <<'PY'
from ai2thor.controller import Controller
Controller().download_binary()
PY
```

The Router also needs `sentence-transformers/all-MiniLM-L6-v2`. Online runs may
use the model ID in `paper.env`; offline runs should download it first and set
`PLANNER_TEXT_MODEL` to the local directory.

### 3. Create the model-server environment

Install a CUDA-compatible Torch build for the machine, followed by the tested
server overlay:

```bash
conda create -n memcompiler-server python=3.12 -y
conda run -n memcompiler-server python -m pip install \
  -r "$MEMCOMPILER_ROOT/requirements/alfred-server.txt"
```

SGLang accepts the Hugging Face model IDs in the example config directly. For
offline runs, download the models first and replace `MODEL_PATH` and
`PHI_MODEL_PATH` with their local directories.

### 4. Obtain the D1 (SFT) initialization checkpoint

This SFT-initialized checkpoint is the policy initialization used by both
evaluation and GRPO. Save it at:

```text
artifacts/alfred/initialization/final.pt
```

We publish the D1 checkpoint we used, recorded in
`configs/alfred/artifacts.example.json` and distributed as a release asset
rather than committed to Git. That release is still in progress, so the
download link is not yet available here. Once it is published, verify the
binary before use:

```bash
echo "dcd72208ba88f9e0b283c53030cddea05eb987dd6d0fe07cc319f153fc22b6f1  artifacts/alfred/initialization/final.pt" \
  | sha256sum -c -
```

To build the checkpoint yourself, run the D1 pipeline below instead.

#### 4.1 Replay expert demonstrations

`scripts/replay_eb_alfred_expert.py` restores each scene in AI2-THOR, executes
the recorded low-level actions, and writes multimodal trajectory records. It
needs the simulator environment and an X display:

```bash
DISPLAY=:1.0 conda run -n embench python scripts/replay_eb_alfred_expert.py \
  --split base \
  --output data/memprism/eb_alfred_expert_trajectories.jsonl
```

#### 4.2 Query the multimodal view teacher

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://api.openai.com/v1

python scripts/generate_eb_alfred_distill_records.py \
  --input data/memprism/eb_alfred_expert_trajectories.jsonl \
  --output data/memprism/eb_alfred_distill_records.pt \
  --output-jsonl logs/memprism/eb_alfred_distill_records.jsonl \
  --model gpt-5.4 \
  --top-k 3 \
  --window-summary-channel legacy
```

The teacher sees observation images, so `--num-history-images` and
`--api-concurrency` control cost and throughput. Use `--mock` for a no-API dry
run of the record format.

#### 4.3 Train the Router

```bash
python scripts/train_memprism_router.py \
  --stage d1 \
  --distill-data data/memprism/eb_alfred_distill_records.pt \
  --feature-mode encoder \
  --window-summary-channel legacy \
  --d1-epochs 3 \
  --batch-size 256 \
  --lr 1e-4 \
  --output-dir checkpoints/memprism_alfred_d1
```

Use the resulting `final.pt` as `INIT_CHECKPOINT` and `REF_CHECKPOINT`. The
`legacy` window-summary channel is a feature contract shared by training and
evaluation; do not mix channels across stages.

#### 4.4 Expected differences from the reported numbers

Running D1 yourself will not necessarily reproduce the paper's numbers. The
teacher labels depend on which multimodal teacher you call and how it decodes,
and those APIs change over time, so a different or updated teacher model,
endpoint, temperature, or top-k shifts the distribution the Router learns.
Replaying expert demonstrations plus one teacher call per labeled decision
point is also expensive in both simulator time and API credit, which is why we
publish the checkpoint above.

### 5. Configure paths

```bash
cp configs/alfred/paper.env.example configs/alfred/paper.env
$EDITOR configs/alfred/paper.env
```

At minimum, set `MEMPRISM_ROOT`, `EMBODIEDBENCH_ROOT`, `ALFRED_ROOT`,
`EMBENCH_PY`, `MEMPRISM_PY`, `MODEL_PATH`, `PHI_MODEL_PATH`, and the Router/
initial/reference checkpoint paths. For offline runs, set `PLANNER_TEXT_MODEL`
to the local MiniLM directory. The legacy `MEMCOMPILER_*` and
`PLANNER_CHECKPOINT` names remain accepted aliases.

Run the preflight:

```bash
bash scripts/alfred/doctor.sh configs/alfred/paper.env
```

## Headless Unity

Start Xorg in a dedicated tmux window. The pinned EmbodiedBench script creates
one screen per NVIDIA GPU:

```bash
tmux new -s memcompiler-x
conda run -n embench python \
  -m embodiedbench.envs.eb_alfred.scripts.startx 1
```

Detach with `Ctrl-b d`. On an eight-GPU node, workers use `:1.0` through
`:1.7`. Never assign the same screen to concurrent Unity workers.

## Quick start

Run a one-task smoke test first:

```bash
bash scripts/alfred/smoke_test.sh configs/alfred/paper.env
```

The smoke test uses `base`, one worker, one display, and a 0.02 sampling ratio.
It starts both SGLang servers when `START_SERVER=1` and
`START_PHI_SERVER=1`.

Then run the complete 150-task evaluation:

```bash
bash scripts/alfred/evaluate.sh configs/alfred/paper.env
```

To attach to servers that are already running on the configured ports, set:

```bash
START_SERVER=0 START_PHI_SERVER=0 \
  bash scripts/alfred/evaluate.sh configs/alfred/paper.env
```

Evaluation results are written to:

```text
running/eb_alfred/<model>_<experiment>/
  worker_<id>/<subset>/
    images/
    memprism_views/episode_<id>/
    structured_events/*.jsonl
    results/
  results/summary.json
```

Result merging is idempotent: an existing merged episode list and summary are
replaced from the current worker outputs.

## GRPO training on official ALFRED

Validate the official ALFRED data layout without starting Unity:

```bash
EMBODIEDBENCH_ROOT="$EMBODIEDBENCH_ROOT" \
  "$EMBENCH_PY" scripts/train_grpo_planner_eb_alfred.py \
  --alfred-root "$ALFRED_ROOT" \
  --validate-data-only \
  --validate-records 10
```

The paper configuration is:

| Parameter | Value |
| --- | ---: |
| task groups per iteration | 8 |
| trajectories per group | 16 |
| trajectories per iteration | 128 |
| rollout workers | 8 |
| maximum environment steps | 30 |
| maximum Router attempts | 60 |
| reward | `success + 0.2 * progress` |
| learning rate | `3e-6` |
| KL coefficient | `0.2` |
| entropy coefficient | `0.0` |
| clipping epsilon | `0.2` |
| update batch size | 512 |
| precision | BF16 |
| rollout temperature | 1.0 |
| seed | 7 |
| validation | all 150 EB-ALFRED tasks every 10 iterations |

Launch training:

```bash
bash scripts/alfred/train_grpo.sh configs/alfred/paper.env
```

GPU assignment in the example config is task model GPU 0, Phi GPU 1, and
Router update GPU 2. The eight Unity workers use screens `:1.0` to `:1.7`.

GRPO compares the 16 rewards within each task group. A constant-reward group
has zero advantage and does not update the optimizer. Checkpoints include the
policy, optimizer, fixed-reference hash, iteration, best validation score, and
Python/NumPy/Torch RNG states.

To resume, keep the same `OUTPUT_DIR` and set:

```bash
RESUME_CHECKPOINT=/path/to/grpo_iter_20.pt
```

in the config or environment before launching. The trainer checks the
reference-checkpoint hash and restores RNG state unless explicitly disabled.

Enable W&B in `configs/alfred/paper.env`:

```bash
WANDB=1
WANDB_ENTITY=your-entity
WANDB_PROJECT=memprism-alfred-grpo
WANDB_NAME=alfred-grpo
```

Log in once with the server or simulator environment:

```bash
"$MEMCOMPILER_PY" -m wandb login
```

Training writes `metrics.jsonl`, public rollout JSONL, worker progress/log
files, validation summaries, and `grpo_iter_<n>.pt` under `OUTPUT_DIR`.

## Reference checkpoint result

Before GRPO, the released ALFRED initialization checkpoint was evaluated on
all 150 EB-ALFRED tasks:

| Metric | Value |
| --- | ---: |
| task success | 0.2067 |
| task progress | 0.2889 |
| invalid-action ratio | 0.2424 |

These numbers are a pipeline sanity reference, not a promise of bitwise
identity across GPU drivers or model-server versions.

## Tests

Run the ALFRED regression suite in the simulator environment:

```bash
export EMBODIEDBENCH_ROOT=/path/to/EmbodiedBench
python -m pytest -q \
  tests/test_eb_alfred_action_parser.py \
  tests/test_eb_alfred_parallel_eval.py \
  tests/test_multimodal_view_alignment.py \
  tests/test_alfred_grpo_training.py \
  tests/test_alfred_grpo_update_invariants.py \
  tests/test_alfred_view_policy_recalibration.py
```

The release baseline is **46 passed**.

Static launcher checks:

```bash
bash -n scripts/alfred/*.sh
bash -n scripts/run_eb_alfred_memcompiler_planner.sh
bash -n scripts/run_eb_alfred_memprism_router.sh
python -m compileall -q \
  agent_system/environments/env_package/eb_alfred \
  scripts/train_grpo_planner_eb_alfred.py \
  scripts/recalibrate_alfred_view_policy.py
```

## Troubleshooting

**Phi returns valid semantics but no boxes.** Check that the stage-2 candidate
is visible in the current post-action RGB frame. Rejected boxes and coordinate
diagnostics are recorded with each structured event.

**Two workers show the same or stale frame.** Confirm that the EmbodiedBench
patch is applied and that `WORKER_DISPLAYS` contains one unique screen per
active worker. `doctor.sh` verifies the patch; the evaluator rejects duplicate
screen assignments.

**A failed action changes EntityState.** The environment feedback must contain
an explicit failure signal. With `ENV_FEEDBACK=1`, explicit failures become
exceptions and their deltas are cleared before memory compilation.

**A server port is already occupied.** Either stop that process or set
`START_SERVER=0`/`START_PHI_SERVER=0` and point `SERVER_PORT` and
`PHI_SERVER_PORT` to compatible OpenAI endpoints.

**Training performs no update.** Inspect `train/constant_group_rate` and
`train/nonzero_advantage_rate`. GRPO intentionally skips a group when all 16
rollouts receive the same reward.

**AI2-THOR fails to start.** Confirm Xorg is still running, `DISPLAY` points to
the assigned screen, NVIDIA OpenGL libraries are available, and no other
worker is using that screen.

**Unity disconnects mid-episode with "socket has been shut down" (EmitFrame).**
AI2-THOR 2.1.0 embeds an old Flask HTTP server built against the pre-1.0
`werkzeug.serving` API; a modern Flask/Werkzeug resolved into the simulator
environment breaks its frame channel. The tested pins in
`requirements/alfred-sim.txt` (`flask==1.1.2`, `werkzeug==1.0.1`,
`itsdangerous==1.1.0`, `jinja2==2.11.3`, `markupsafe==1.1.1`) are required; do
not upgrade them.

**Validation or evaluation is far slower than expected.** With
`PLANNER_DEVICE=cpu` every worker runs the planner forward on CPU, and each
worker defaults to using all cores. On a many-core node this oversubscribes the
CPU (e.g. 8 workers on 253 cores drove load average to ~980 and made the
150-task validation ~5x slower). Set `OMP_NUM_THREADS` (and its `MKL_/OPENBLAS_/
NUMEXPR_` siblings) so `NUM_WORKERS * OMP_NUM_THREADS` stays well under the core
count; `OMP_NUM_THREADS=8` is a safe default for 8 workers. Check `uptime` --
load average should be well below the core count.

## Acknowledgements

MemPrism was developed from
[AgentOCR](https://github.com/langfengQ/AgentOCR), which itself builds on
[verl-agent](https://github.com/langfengQ/verl-agent) and
[veRL](https://github.com/volcengine/verl). The ALFRED pipeline uses
[EmbodiedBench](https://github.com/EmbodiedBench/EmbodiedBench),
[ALFRED](https://github.com/askforalfred/alfred), AI2-THOR, Qwen, SGLang, and
Sentence Transformers. Their licenses and model terms remain applicable.

## License

This repository is distributed under the Apache License 2.0. See `LICENSE`
and `Notice.txt`. External repositories, datasets, and model weights are not
relicensed by this project.
