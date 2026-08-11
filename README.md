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

Rendering is deliberately deterministic:

- TemporalTrace and DependencyChain show changes as `key->new value`, without
  entity names or old values in that field.
- EntityState groups history by entity and shows
  `key: value(step a)->value(step b)->value(step c)`.
- An explicit environment failure marks the event as an exception and forces an
  empty delta. A visually unchanged but successful action is not treated as a
  failure.

The action order is a checkpoint contract. See
[`docs/terminology.md`](docs/terminology.md) for the naming and compatibility
contract, including the pre-rename `MemCompiler*` aliases that remain
available.

## Two reproduction paths

Every benchmark in this repository follows the same three stages:

```text
D1 (SFT) Router distillation  ->  grouped GRPO  ->  evaluation
```

D1 is where reproduction is hardest and most expensive, so there are two ways
to run this repository.

### Path A — start from our published D1 checkpoint (recommended)

Download the D1 Router checkpoint we used for our results, verify its SHA256,
and start at GRPO or evaluation. Distillation is skipped entirely.

**We recommend this path.** It removes the API cost of distillation, and it
fixes the Router initialization to the exact one behind our reported numbers,
which is the only way to compare against them on equal footing.

| Benchmark | What to run |
| --- | --- |
| ALFRED / EB-ALFRED | Install (steps 1–3, 5), download the checkpoint in step 4, then [GRPO training](#grpo-training-on-official-alfred) or [Quick start](#quick-start) evaluation |
| ALFWorld | Install (steps 1–2), download the checkpoint in step 3, then the [smoke test](#4-smoke-test) and [default GRPO run](#6-default-grpo-run); skip section 5 |
| Mind2Web | Download the checkpoint, then [grouped GRPO on replay](#grouped-grpo-on-replay) or [replay evaluation](#replay-evaluation); skip the D1 pipeline |

The checkpoints are distributed as release assets rather than committed to Git,
and their identities are recorded in `configs/alfred/artifacts.example.json`.
**That release is still in progress, so the download links are not yet
available here.** Until they are, Path B is the only way to obtain a D1
checkpoint.

### Path B — build everything from scratch

Run the full D1 pipeline yourself: reference rollouts, view-teacher labeling,
and soft-distillation training, then GRPO and evaluation. Every benchmark
section below documents its complete D1 commands.

Two caveats apply. The teacher distribution depends on which reference policy
and view teacher you call and on how they decode, and those APIs change over
time, so a different or updated teacher, endpoint, temperature, or top-k will
shift the labels and **may not reproduce the reported numbers**. Distillation
is also the expensive part of this repository, because it issues one teacher
call per labeled decision point across the training split.

Choose Path B if you want to study the distillation stage itself, swap in a
different teacher, or extend MemPrism to a new benchmark.

---

# ALFRED / EB-ALFRED

This section documents the **official ALFRED training** and **EB-ALFRED
evaluation** pipeline.

The released ALFRED configuration uses:

- **Qwen2.5-VL-7B-Instruct** as the task policy;
- **Qwen3.5-2B** as the two-stage event annotator, Phi;
- **all-MiniLM-L6-v2** for Router text features.

Phi is called twice per event. Stage 1 extracts semantic fields and sparse
`{"key": ..., "new_value": ...}` deltas. Stage 2 receives only validated,
event-related entity candidates and predicts their boxes in the current RGB
frame. This separation prevents free-form visual detections from changing the
semantic event.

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
export MEMPRISM_ROOT=$(pwd)
export EMBODIEDBENCH_ROOT=$(dirname "$MEMPRISM_ROOT")/EmbodiedBench
export ALFRED_ROOT=$(dirname "$MEMPRISM_ROOT")/alfred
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
  -r "$MEMPRISM_ROOT/requirements/alfred-sim.txt"
```

The launchers add both repositories to `PYTHONPATH`, so installing MemPrism's
inherited full veRL dependency set is not required for ALFRED rollouts.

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
conda create -n memprism-server python=3.12 -y
conda run -n memprism-server python -m pip install \
  -r "$MEMPRISM_ROOT/requirements/alfred-server.txt"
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

#### Path A: download our checkpoint (recommended)

We publish the D1 checkpoint we used, recorded in
`configs/alfred/artifacts.example.json` and distributed as a release asset
rather than committed to Git. That release is still in progress, so the
download link is not yet available here. Once it is published, verify the
binary before use:

```bash
echo "dcd72208ba88f9e0b283c53030cddea05eb987dd6d0fe07cc319f153fc22b6f1  artifacts/alfred/initialization/final.pt" \
  | sha256sum -c -
```

Then continue at step 5. Sections 4.1 to 4.3 can be skipped.

#### Path B: build the checkpoint yourself

Run sections 4.1 to 4.3 in order.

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
point is also expensive in both simulator time and API credit. This is why we
recommend Path A and publish the checkpoint above.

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
tmux new -s memprism-x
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
It starts both SGLang servers when `START_SERVER=1` and `START_PHI_SERVER=1`.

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
"$MEMPRISM_PY" -m wandb login
```

Training writes `metrics.jsonl`, public rollout JSONL, worker progress/log
files, validation summaries, and `grpo_iter_<n>.pt` under `OUTPUT_DIR`.

## Reference checkpoint result

Before GRPO, the D1 initialization checkpoint was evaluated on all 150
EB-ALFRED tasks:

| Metric | Value |
| --- | ---: |
| task success | 0.2067 |
| task progress | 0.2889 |
| invalid-action ratio | 0.2424 |

These numbers are a pipeline sanity reference, not a promise of bitwise
identity across GPU drivers or model-server versions.

## ALFRED troubleshooting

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
the assigned screen, NVIDIA OpenGL libraries are available, and no other worker
is using that screen.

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

---

# ALFWorld

This section reproduces the **ALFWorld Router pipeline**: D1 (SFT) distillation
from a strong view teacher, followed by on-policy grouped GRPO on ALFWorld text
games.

Section 5 documents the full D1 pipeline. If you only want the GRPO stage, skip
it and start from the D1 checkpoint described there.

The legacy environment name, planner-named variables, checkpoint paths, and
`scripts/run_grpo_planner_alfworld.sh` remain supported and execute the same
training/evaluation implementation. Canonical new automation may call the
wrapper below with the same environment variables and arguments:

```bash
bash scripts/run_grpo_router_alfworld.sh --save-rollouts
```

## What is trained

```text
ALFWorld text observation + goal + EventStream
                    |
                    v
          MiniLM encoder + 144-action Router
                    |
                    v
        Composer + deterministic Render module
                    |
                    v
  rendered view + recent trace -> frozen Qwen task policy
                    |
                    v
              admissible ALFWorld action
```

Only the Router is updated. The Qwen task policy, Phi event extractor,
Composer, Render module, and D1 reference Router are frozen. A group contains
multiple sampled trajectories for the same game. Success receives reward `1`;
failure receives `0`. Terminal rewards are normalized within the group and
applied to every Router action in the trajectory. The objective is clipped
GRPO with `KL(pi_D1 || pi_theta)` and an entropy bonus.

The legacy `planner` train-mode value trains the Router transformer and the
144-way action head while freezing the entity-hint head. `head` and
`encoder_head` are available for ablations, but are not the default
reproduction setting.

## Hardware and models

The public launcher is configured for a four-A100 node:

| GPU | Process |
| --- | --- |
| 0 | Phi event-extractor vLLM server |
| 1, 2 | frozen Qwen2.5-VL-7B task-policy vLLM server, TP=2 |
| 3 | Router update |

ALFWorld rollouts use CPU Ray workers. The required model weights are not in
the repository:

- task policy: `Qwen2.5-VL-7B-Instruct`;
- Phi event extractor: `Qwen3-VL-2B-Instruct`;
- Router text encoder: `sentence-transformers/all-MiniLM-L6-v2`;
- D1 Router cold-start checkpoint.

MiniLM is resolved through Hugging Face Transformers on first use unless it is
already in the configured cache. Offline runs must pre-populate
`MEMPRISM_MODEL_CACHE` as shown below.

## 1. Install

Use Linux and Python 3.10 or later. Install a PyTorch build compatible with the
machine's CUDA driver before installing the remaining packages:

```bash
conda create -n memprism python=3.10 -y
conda activate memprism

# Replace cu128 with the PyTorch CUDA wheel index appropriate for your driver.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install "vllm>=0.8.5,<=0.11.0" "transformers>=4.55.2,<5.0" omegaconf gymnasium pyyaml textworld
```

`requirements.txt` is the repository-wide dependency list; the final command
adds the runtime packages used by the vendored ALFWorld text environment and
the vLLM launcher. vLLM 0.11.0 requires `transformers>=4.55.2` but is
incompatible with the `transformers` 5.x line (the tokenizer API removed
`all_special_tokens_extended`, which vLLM still calls), so the
`transformers>=4.55.2,<5.0` pin is required; `requirements.txt` carries the
same constraint.

## 2. Download ALFWorld data

Install the official ALFWorld package to obtain the data downloader. MemPrism
uses its vendored ALFWorld environment implementation at runtime. Avoid the
`[full]` extra: it pulls `visdom`, which fails to build on `setuptools>=83`
(it imports the removed `pkg_resources` module). The runtime only needs the
downloader and the textworld backend, so a plain install suffices.

```bash
pip install alfworld

export ALFWORLD_DATA=/path/to/alfworld_data
alfworld-download
```

Alternatively, follow the source-install instructions in the official
[ALFWorld repository](https://github.com/alfworld/alfworld): install it with
`pip install -e .` (again without `[full]`), set `ALFWORLD_DATA`, then run
`python scripts/alfworld-download`.

The trainer expects:

```text
$ALFWORLD_DATA/
  json_2.1.1/
    train/
    valid_seen/
    valid_unseen/
  logic/
    alfred.pddl
    alfred.twl2
```

It rolls out `train` and validates on `valid_seen` (`eval_in_distribution`).
The loader retains solvable, supported games and excludes the unsupported
`movable` and `Sliced` variants.

## 3. Place the model weights and cold-start checkpoint

Download the models and the D1 Router checkpoint to local storage:

```bash
export POLICY_MODEL=/models/Qwen2.5-VL-7B-Instruct
export PHI_MODEL=/models/Qwen3-VL-2B-Instruct
export INIT_CKPT=/checkpoints/memprism_alfworld_d1.pt
export MEMPRISM_MODEL_CACHE=/models/cache

# MiniLM must resolve at this path for offline runs:
# $MEMPRISM_MODEL_CACHE/sentence-transformers/all-MiniLM-L6-v2
test -f "$INIT_CKPT"
test -f "$MEMPRISM_MODEL_CACHE/sentence-transformers/all-MiniLM-L6-v2/config.json"
```

`INIT_CKPT` is both the initial trainable policy and, by default, the fixed D1
reference policy for the KL term. Keep it unchanged during a fresh GRPO run.

**Path A (recommended):** use the published ALFWorld D1 checkpoint as
`INIT_CKPT` and go straight to section 4. Section 5 can be skipped entirely.
That release is still in progress, so the download link is not yet available
here.

**Path B:** produce `INIT_CKPT` yourself by running section 5 first.

## 4. Smoke test

The launcher starts the two vLLM servers, waits for their health endpoints,
runs GRPO, then stops the servers on exit. From the repository root:

```bash
WANDB=0 \
ALFWORLD_DATA="$ALFWORLD_DATA" \
POLICY_MODEL="$POLICY_MODEL" \
PHI_MODEL="$PHI_MODEL" \
INIT_CKPT="$INIT_CKPT" \
MEMPRISM_MODEL_CACHE="$MEMPRISM_MODEL_CACHE" \
ITERATIONS=1 \
SAMPLES_PER_ITERATION=2 \
GROUP_SIZE=2 \
MAX_STEPS=2 \
API_CONCURRENCY=2 \
VAL_EVERY=1 \
VAL_GAMES=2 \
bash scripts/run_grpo_planner_alfworld.sh --save-rollouts
```

This checks the data layout, Ray workers, both model APIs, checkpoint loading,
optimizer update, checkpoint writing, and validation. With only two rollout
trajectories, both rewards may be identical, yielding no policy-gradient
update; that is expected for a smoke test.

## 5. D1 (SFT) distillation

**Path B only.** If you are using our published D1 checkpoint, skip to section
6.

This stage produces `INIT_CKPT`. It has two API-driven steps and one local
training step.

### 5.1 Steps A and B: reference rollout and view-teacher labels

`scripts/run_alfworld_reference_distill_pipeline.py` runs both steps. Step A
rolls out an LLM reference policy in ALFWorld and saves trajectories; step B
asks the view teacher for a top-k distribution over the 144 view actions at
each decision point.

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://api.openai.com/v1

python scripts/run_alfworld_reference_distill_pipeline.py \
  --alfworld-data "$ALFWORLD_DATA" \
  --split train \
  --reference-model gpt-5.4 \
  --teacher-model gpt-5.4 \
  --top-k 5 \
  --env-num 8 \
  --max-steps 50 \
  --trajectory-out data/memprism/alfworld_reference_trajectories.jsonl \
  --metrics-out logs/memprism/alfworld_reference_metrics.json \
  --distill-out data/memprism/alfworld_distill_records.pt \
  --distill-jsonl logs/memprism/alfworld_distill_records.jsonl \
  --resume
```

Both models are configurable. `--reference-model` drives step A, and
`--teacher-model` produces the view labels; both default to `--model`. Use
`--api-concurrency` and `--teacher-api-concurrency` to match your rate limits,
and `--resume` to continue an interrupted run. By default only successful
reference trajectories are labeled; pass `--save-all-trajectories` to keep all
of them.

### 5.2 Step D1: train the Router on the teacher distribution

```bash
python scripts/train_memprism_router.py \
  --stage d1 \
  --distill-data data/memprism/alfworld_distill_records.pt \
  --feature-mode encoder \
  --window-summary-channel legacy \
  --d1-epochs 3 \
  --batch-size 256 \
  --lr 1e-4 \
  --output-dir checkpoints/memprism_alfworld_d1
```

Use the resulting `final.pt` as `INIT_CKPT` in section 3. ALFWorld checkpoints
must keep `--window-summary-channel legacy`; that value is a feature contract
between training and evaluation.

### 5.3 Expected differences from the reported numbers

Running D1 yourself will not necessarily reproduce the paper's numbers. The
teacher distribution depends on the reference policy and the view teacher, and
those APIs change over time; a different or updated teacher model, a different
endpoint, decoding temperature, top-k, or the set of trajectories that happen
to succeed in step A all shift the labels the Router learns from.

Steps A and B are also the expensive part of this repository: they issue one
reference-policy call per environment step and one teacher call per labeled
decision point across the training split, so a full run costs a substantial
amount of API credit. This is why we recommend Path A.

## 6. Default GRPO run

The checked-in defaults reproduce the final ALFWorld GRPO configuration:

| Parameter | Value |
| --- | ---: |
| iterations | 100 |
| task groups per iteration | 8 |
| trajectories per group | 16 |
| maximum episode steps | 50 |
| train mode | `planner` |
| learning rate | `3e-6` |
| clipped-ratio epsilon | `0.2` |
| KL coefficient | `0.2` |
| entropy coefficient | `0.003` |
| update epochs | 1 |
| validation | 140 `valid_seen` games every 5 iterations |
| Router rollout temperature | 1.0 |
| task-policy temperature | 0.0 |
| VLM image long side | 672 px |

Authenticate W&B once if it is enabled:

```bash
wandb login
```

Launch training:

```bash
WANDB=1 \
WANDB_ENTITY=your-wandb-entity \
WANDB_PROJECT=memprism-view \
WANDB_RUN_NAME=alfworld-grpo-d1-planner \
ALFWORLD_DATA="$ALFWORLD_DATA" \
POLICY_MODEL="$POLICY_MODEL" \
PHI_MODEL="$PHI_MODEL" \
INIT_CKPT="$INIT_CKPT" \
OUTPUT_DIR=checkpoints/alfworld_grpo_d1 \
PHI_GPUS=0 PHI_TP=1 \
POLICY_GPUS=1,2 POLICY_TP=2 \
TRAIN_DEVICE=cuda:3 \
ITERATIONS=100 \
SAMPLES_PER_ITERATION=8 \
GROUP_SIZE=16 \
MAX_STEPS=50 \
LR=3e-6 \
KL_COEF=0.2 \
ENTROPY_COEF=0.003 \
UPDATE_EPOCHS=1 \
VAL_EVERY=5 \
VAL_GAMES=140 \
bash scripts/run_grpo_planner_alfworld.sh --save-rollouts
```

On an eight-GPU node, a practical layout is Phi on GPU 0, task policy on GPUs
1--4 with `POLICY_GPUS=1,2,3,4 POLICY_TP=4`, and the Router update on GPU 5
with `TRAIN_DEVICE=cuda:5`. Never assign the update device to a vLLM server.

## Outputs, validation, and W&B

Every iteration appends metrics to `OUTPUT_DIR/metrics.jsonl`. The trainer saves
`grpo_iter_<N>.pt`, updates `best.pt` when validation improves, and saves
`final.pt` at the end. `--save-rollouts` additionally writes
`rollouts_iter_<N>.jsonl`.

Key W&B metrics:

- `train/success`: on-policy sampled training success; this is naturally noisy;
- `val/success`: greedy Router success on the fixed `valid_seen` subset; use
  this for checkpoint selection;
- `update/kl_to_d1`: categorical KL from the fixed D1 policy to the current
  Router; a persistent increase indicates policy drift;
- `update/entropy` and `val/rollout_entropy`: Router exploration/diversity;
- `train/nonzero_advantage_rate`: how often trajectory groups have mixed
  rewards. All-equal groups intentionally have zero advantage;
- `train/valid_action_rate`, `train/parse_failed_rate`, and
  `train/snapped_action_rate`: task-policy interface health;
- `train/argmax_changed_rate` and `train/view_*`: Router drift relative to D1.

Validation uses Router argmax and task-policy temperature `0.0`. It evaluates
exactly `VAL_GAMES` eligible games, not the entire split unless `VAL_GAMES` is
set to the full eligible-game count.

## Resume

Keep the original D1 checkpoint in `INIT_CKPT` and use the latest GRPO
checkpoint as `RESUME_CKPT`:

```bash
WANDB=1 \
ALFWORLD_DATA="$ALFWORLD_DATA" \
POLICY_MODEL="$POLICY_MODEL" \
PHI_MODEL="$PHI_MODEL" \
INIT_CKPT="$INIT_CKPT" \
RESUME_CKPT=checkpoints/alfworld_grpo_d1/grpo_iter_40.pt \
OUTPUT_DIR=checkpoints/alfworld_grpo_d1 \
PHI_GPUS=0 PHI_TP=1 \
POLICY_GPUS=1,2 POLICY_TP=2 \
TRAIN_DEVICE=cuda:3 \
ITERATIONS=100 \
bash scripts/run_grpo_planner_alfworld.sh
```

The trainer restores model, optimizer, scheduler/scaler state when present and
continues from checkpoint iteration + 1. Use `NO_RESUME_OPTIMIZER=1` only when
you intentionally want a fresh optimizer state.

## ALFWorld troubleshooting

**`ALFWORLD_DATA is incomplete`.** Confirm that `train`, `valid_seen`,
`valid_unseen`, `alfred.pddl`, and `alfred.twl2` exist at the paths shown
above.

**A vLLM server is not healthy.** Check the model path, GPU assignment,
tensor-parallel size, CUDA/vLLM compatibility, and free GPU memory. The
launcher waits five minutes, then cleans up the servers it started.

**W&B has no run.** A run appears only after the trainer starts and reaches its
first log call. Check `WANDB=1`, `wandb login`, `WANDB_MODE`, and outbound
network access. `WANDB=0` disables it by design.

**No policy update.** Inspect `train/nonzero_advantage_rate`. Grouped GRPO has
no policy gradient when every trajectory in a group gets the same reward. This
is common in tiny smoke tests; use the default group size for real training.

**`train/parse_failed_rate` is high.** Ensure the task-policy server is serving
the intended Qwen2.5-VL model. The trainer retries malformed/invalid actions
and logs API failures and invalid-action retries separately.

---

# Mind2Web

This section evaluates a MemPrism Router under **teacher-forced offline
replay**. The task policy predicts `CLICK`, `TYPE`, or `SELECT`, but the next
page snapshot and the event appended to `EventStream` come from the human
trajectory. Exact episode success is therefore not closed-loop browser success.

## D1 (SFT) training

**Path B only.** If you are using our published Mind2Web D1 checkpoint, skip to
[grouped GRPO on replay](#grouped-grpo-on-replay) and point
`--router-checkpoint` at it. That release is still in progress, so the download
link is not yet available here.

The Mind2Web Router is trained with action-conditioned supervised
initialization:

1. prepare compact reference trajectories from Mind2Web;
2. query a view teacher for a soft distribution over the 144 view actions;
3. preprocess observation, goal, window, and global-stat features;
4. train the Router with the D1 soft-distillation objective.

Activate an environment containing PyTorch, `torchrun`, Transformers, and the
repository dependencies. Then provide dataset and teacher configuration:

```bash
export MIND2WEB_DATA=/path/to/Mind2Web
export TEACHER_PRESET=deepseek
export TEACHER_MODEL=your-teacher-model
export TEACHER_BASE_URL=https://your-endpoint/v1
export TEACHER_API_KEY_ENV=TEACHER_API_KEY
export TEACHER_API_KEY=...

OUTPUT_DIR=checkpoints/memprism_router_mind2web_d1 \
WANDB=0 \
bash scripts/run_mind2web_planner_sft.sh
```

The legacy script name is retained for reproducibility. It delegates supervised
training to the canonical `scripts/train_memprism_router.py` entry point.
Mind2Web checkpoints use the `action_frequency` window-summary channel; use the
same channel at evaluation time.

The script runs the whole pipeline through
`scripts/run_mind2web_distill_pipeline.py`. Set `PIPELINE_STEP` to run one
stage at a time, and `TRAJECTORY_OUT`, `DISTILL_OUT`, and
`PREPROCESSED_OUTPUT_DIR` to control where each intermediate artifact lands.

### Expected differences from the reported numbers

Running D1 yourself will not necessarily reproduce the paper's numbers. The
teacher labels depend on which view teacher you call and how it decodes, and
those APIs change over time, so a different or updated teacher model, endpoint,
temperature, or top-k shifts the distribution the Router learns from. Labeling
every decision point across the training split is also expensive in API credit.
This is why we recommend Path A.

## Grouped GRPO on replay

Mind2Web transitions are teacher-forced, so this stage optimizes view selection
under the state distribution of the human trajectories rather than closed-loop
web control. For each task the trainer samples `--group-size` view-action
trajectories, replays each one, scores it from step-level correctness,
normalizes returns within the task group, and applies the same clipped GRPO
objective as the ALFWorld stage. Only the Router is updated.

```bash
python scripts/train_grpo_router_mind2web.py \
  --mind2web-data "$MIND2WEB_DATA" \
  --index-parquet data/mind2web_evolvingrl_style/train.parquet \
  --router-checkpoint checkpoints/memprism_router_mind2web_d1/final.pt \
  --output-dir checkpoints/memprism_router_mind2web_grpo \
  --window-summary-channel action_frequency \
  --tasks-per-iteration 8 \
  --group-size 16 \
  --reward action_accuracy \
  --api-base http://localhost:8000/v1 \
  --model-name Qwen/Qwen2.5-VL-7B-Instruct \
  --save-rollouts
```

`--reward` selects the trajectory return: `action_accuracy` (mean step
correctness), `episode_success` (exact match on every step), or `mixed`
(`action_accuracy + --episode-success-coef * success`). As in ALFWorld, a group
whose replays all earn the same return has zero advantage and produces no
gradient, so `mixed` is useful when exact-match returns are sparse.

`--mock` runs the loop with gold actions instead of the task policy, which is
the cheapest way to check the data path. `--phi-backend` accepts the same
values as the evaluator, and `--window-summary-channel` must match the channel
used by the D1 checkpoint.

Every iteration appends metrics to `OUTPUT_DIR/metrics.jsonl` and saves
`grpo_iter_<N>.pt`; `--save-rollouts` also writes per-trajectory returns and
selected view actions.

## Replay evaluation

Prepare the index parquet first:

```bash
python scripts/prepare_mind2web_parquet.py \
  --mind2web-data "$MIND2WEB_DATA" \
  --output data/mind2web_evolvingrl_style/test.parquet
```

Then run the Router path with explicit assets:

```bash
export POLICY_MODEL=/path/to/Qwen2.5-VL-7B-Instruct
export ROUTER_CKPT=checkpoints/memprism_router_mind2web_d1/final.pt
export INDEX_PARQUET=data/mind2web_evolvingrl_style/test.parquet

PLANNER_CKPT="$ROUTER_CKPT" \
WINDOW_SUMMARY_CHANNEL=action_frequency \
bash scripts/run_mind2web_planner_phi_transition_eval.sh
```

The evaluator reports step action accuracy, episode-averaged action accuracy,
exact episode success, parse failures, and invalid references. Report the
`test_task`, `test_website`, and `test_domain` splits separately.

---

# Open-source hygiene

Do not commit model weights, checkpoints, datasets, run directories, W&B data,
machine-specific paths, or secrets.

# Acknowledgements and license

MemPrism was developed from
[AgentOCR](https://github.com/langfengQ/AgentOCR), which builds on
[verl-agent](https://github.com/langfengQ/verl-agent) and
[veRL](https://github.com/volcengine/verl). The benchmark paths also use
[ALFRED](https://github.com/askforalfred/alfred),
[EmbodiedBench](https://github.com/EmbodiedBench/EmbodiedBench),
[ALFWorld](https://github.com/alfworld/alfworld), Mind2Web, AI2-THOR, Qwen,
SGLang, vLLM, and Sentence Transformers. Their licenses and model/data terms
remain applicable.

This repository is distributed under the Apache License 2.0. See `LICENSE` and
`Notice.txt`. External repositories, datasets, and model weights are not
relicensed by this project.
