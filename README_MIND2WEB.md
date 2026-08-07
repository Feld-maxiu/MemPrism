# MemPrism: Mind2Web offline replay

The checked-in Mind2Web path evaluates a MemPrism Router under
**teacher-forced offline replay**. The task policy predicts `CLICK`, `TYPE`, or
`SELECT`, but the next page snapshot and the event appended to `EventStream`
come from the human trajectory. Exact episode success is therefore not
closed-loop browser success.

## Training

The Mind2Web Router is trained with action-conditioned supervised
initialization:

1. prepare compact reference trajectories from Mind2Web;
2. query a view teacher for a soft distribution over the 144 view actions;
3. preprocess observation, goal, window, and global-stat features;
4. train the Router with the D1 soft-distillation objective.

## Train the Router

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

## Compatibility

Existing `evaluate_memcompiler_planner_mind2web.py`, planner-named flags, and
pre-rename checkpoint paths remain readable. New code should use
`scripts/evaluate_memprism_router_mind2web.py` and Router terminology. The 144
joint action indices and model state-dict keys are unchanged.
