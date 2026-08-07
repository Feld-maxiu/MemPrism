# MemPrism: ALFWorld grouped-GRPO reproduction

This guide reproduces the **ALFWorld Router pipeline**: D1 (SFT) distillation
from a strong view teacher, followed by on-policy grouped GRPO on ALFWorld text
games.

Section 5 documents the full D1 pipeline. If you only want the GRPO stage, skip
it and start from the released D1 checkpoint described there. The top-level
[README.md](README.md) links the separate ALFRED and Mind2Web pipelines.

The command blocks below are a compatibility contract. The legacy environment
name, planner-named variables, checkpoint paths, and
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
| 3 | planner update |

ALFWorld rollouts use CPU Ray workers. The required model weights are not in
the repository:

- task policy: `Qwen2.5-VL-7B-Instruct`;
- Phi event extractor: `Qwen3-VL-2B-Instruct`;
- planner text encoder: `sentence-transformers/all-MiniLM-L6-v2`;
- released D1 planner cold-start checkpoint.

MiniLM is resolved through Hugging Face Transformers on first use unless it is
already in the configured cache. Offline runs must pre-populate
`MEMPRISM_MODEL_CACHE` as shown below.

## 1. Install

Use Linux and Python 3.10 or later. Install a PyTorch build compatible with the
machine's CUDA driver before installing the remaining packages:

```bash
conda create -n MemCompiler python=3.10 -y
conda activate MemCompiler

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

It rolls out `train` and validates on `valid_seen`
(`eval_in_distribution`). The loader retains solvable, supported games and
excludes the unsupported `movable` and `Sliced` variants.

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

To produce this checkpoint yourself, see [section 5](#5-d1-sft-distillation).
We also publish the D1 checkpoints we used; that release is still in progress,
so the download link is not yet available here.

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
trajectories, both rewards may be identical, yielding no policy-gradient update;
that is expected for a smoke test.

## 5. D1 (SFT) distillation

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
amount of API credit.

For those two reasons we publish the D1 checkpoints used for our results, so
the GRPO stage can be reproduced without paying for distillation. That release
is still in progress and the download link is not yet available here.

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
| planner rollout temperature | 1.0 |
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
1--4 with `POLICY_GPUS=1,2,3,4 POLICY_TP=4`, and the planner update on GPU 5
with `TRAIN_DEVICE=cuda:5`. Never assign the update device to a vLLM server.

## Outputs, validation, and W&B

Every iteration appends metrics to `OUTPUT_DIR/metrics.jsonl`. The trainer saves
`grpo_iter_<N>.pt`, updates `best.pt` when validation improves, and saves
`final.pt` at the end. `--save-rollouts` additionally writes
`rollouts_iter_<N>.jsonl`.

Key W&B metrics:

- `train/success`: on-policy sampled training success; this is naturally noisy;
- `val/success`: greedy planner success on the fixed `valid_seen` subset; use
  this for checkpoint selection;
- `update/kl_to_d1`: categorical KL from the fixed D1 policy to the current
  planner; a persistent increase indicates policy drift;
- `update/entropy` and `val/rollout_entropy`: planner exploration/diversity;
- `train/nonzero_advantage_rate`: how often trajectory groups have mixed
  rewards. All-equal groups intentionally have zero advantage;
- `train/valid_action_rate`, `train/parse_failed_rate`, and
  `train/snapped_action_rate`: task-policy interface health;
- `train/argmax_changed_rate` and `train/view_*`: planner drift relative to D1.

Validation uses planner argmax and task-policy temperature `0.0`. It evaluates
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

## Troubleshooting

**`ALFWORLD_DATA is incomplete`.** Confirm that `train`, `valid_seen`,
`valid_unseen`, `alfred.pddl`, and `alfred.twl2` exist at the paths shown
above.

**A vLLM server is not healthy.** Check the model path, GPU assignment,
tensor-parallel size, CUDA/vLLM compatibility, and free GPU memory. The
launcher waits five minutes, then cleans up the servers it started.

**W&B has no run.** A run appears only after the trainer starts and reaches its
first log call. Check `WANDB=1`, `wandb login`, `WANDB_MODE`, and outbound
network access. `WANDB=0` disables it by design.

**No policy update.** Inspect `train/nonzero_advantage_rate`. Sparse GRPO has
no policy gradient when every trajectory in a group gets the same reward. This
is common in tiny smoke tests; use the default group size for real training.

**`train/parse_failed_rate` is high.** Ensure the task-policy server is serving
the intended Qwen2.5-VL model. The trainer retries malformed/invalid actions
and logs API failures and invalid-action retries separately.
