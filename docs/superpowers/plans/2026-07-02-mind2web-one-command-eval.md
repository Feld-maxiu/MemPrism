# Mind2Web One-Command Eval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a single-command Linux launcher that starts a 4xA100 vLLM server for Qwen2.5-VL-7B, waits for readiness, runs the Evolving-RL-style Mind2Web evaluator, and always cleans up the background server.

**Architecture:** Reuse the repository's existing `run_*.sh` launcher pattern instead of teaching `evaluate_qwen_mind2web.py` to spawn subprocesses. Keep the evaluator unchanged except for the already-added fail-fast API behavior; put orchestration, defaults, and cleanup in one focused bash script.

**Tech Stack:** Bash, vLLM, curl health checks, existing Python evaluator, pytest content checks.

---

### Task 1: Add a failing test for the launcher contract

**Files:**
- Create: `tests/test_run_qwen_mind2web_eval_script.py`
- Test: `tests/test_run_qwen_mind2web_eval_script.py`

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path


def test_run_qwen_mind2web_eval_script_contains_expected_launcher_contract():
    script_path = Path("scripts/run_qwen_mind2web_eval.sh")
    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")

    expected_snippets = [
        'POLICY_MODEL="${POLICY_MODEL:-/home/Administrator/models/Qwen2.5-VL-7B-Instruct}"',
        'MIND2WEB_DATA="${MIND2WEB_DATA:-/home/Administrator/.cache/Mind2Web_ms}"',
        'INDEX_PARQUET="${INDEX_PARQUET:-data/mind2web_evolvingrl_style/test.parquet}"',
        'POLICY_GPUS="${POLICY_GPUS:-0,1,2,3}"',
        'POLICY_TP="${POLICY_TP:-4}"',
        '--served-model-name "${SERVED_MODEL_NAME}"',
        'curl -s "http://localhost:${POLICY_PORT}/health"',
        'python "${REPO_ROOT}/scripts/evaluate_qwen_mind2web.py"',
        '--mind2web-data "${MIND2WEB_DATA}"',
        '--index-parquet "${INDEX_PARQUET}"',
        '--api-base "http://localhost:${POLICY_PORT}/v1"',
        'trap cleanup EXIT',
    ]

    for snippet in expected_snippets:
        assert snippet in content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_run_qwen_mind2web_eval_script.py -q`
Expected: FAIL because `scripts/run_qwen_mind2web_eval.sh` does not exist yet.

- [ ] **Step 3: Commit**

```bash
git add tests/test_run_qwen_mind2web_eval_script.py
git commit -m "test: specify Mind2Web one-command eval launcher"
```

### Task 2: Implement the bash launcher

**Files:**
- Create: `scripts/run_qwen_mind2web_eval.sh`
- Modify: `docs/superpowers/plans/2026-07-02-mind2web-one-command-eval.md`
- Test: `tests/test_run_qwen_mind2web_eval_script.py`

- [ ] **Step 1: Write minimal implementation**

```bash
#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POLICY_MODEL="${POLICY_MODEL:-/home/Administrator/models/Qwen2.5-VL-7B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen2.5-VL-7B-Instruct}"
MIND2WEB_DATA="${MIND2WEB_DATA:-/home/Administrator/.cache/Mind2Web_ms}"
INDEX_PARQUET="${INDEX_PARQUET:-data/mind2web_evolvingrl_style/test.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-results/mind2web_qwen25vl7b_evolvingrl_style}"
POLICY_PORT="${POLICY_PORT:-8000}"
POLICY_GPUS="${POLICY_GPUS:-0,1,2,3}"
POLICY_TP="${POLICY_TP:-4}"

cleanup() {
    kill "${POLICY_PID:-}" 2>/dev/null || true
    wait "${POLICY_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

CUDA_VISIBLE_DEVICES="${POLICY_GPUS}" vllm serve "${POLICY_MODEL}" \
    --port "${POLICY_PORT}" \
    --tensor-parallel-size "${POLICY_TP}" \
    --served-model-name "${SERVED_MODEL_NAME}" &
POLICY_PID=$!

for _ in $(seq 1 180); do
    curl -s "http://localhost:${POLICY_PORT}/health" >/dev/null 2>&1 && break
    sleep 2
done

python "${REPO_ROOT}/scripts/evaluate_qwen_mind2web.py" \
    --mind2web-data "${MIND2WEB_DATA}" \
    --index-parquet "${INDEX_PARQUET}" \
    --api-base "http://localhost:${POLICY_PORT}/v1" \
    --model-name "${SERVED_MODEL_NAME}" \
    --output-dir "${OUTPUT_DIR}"
```

- [ ] **Step 2: Run test to verify it passes**

Run: `python -m pytest tests/test_run_qwen_mind2web_eval_script.py -q`
Expected: PASS

- [ ] **Step 3: Run shell syntax verification**

Run: `bash -n scripts/run_qwen_mind2web_eval.sh`
Expected: exit 0

- [ ] **Step 4: Commit**

```bash
git add scripts/run_qwen_mind2web_eval.sh tests/test_run_qwen_mind2web_eval_script.py docs/superpowers/plans/2026-07-02-mind2web-one-command-eval.md
git commit -m "feat: add one-command Mind2Web eval launcher"
```

### Task 3: Verify the launcher fits the Mind2Web baseline flow

**Files:**
- Modify: `scripts/run_qwen_mind2web_eval.sh`
- Test: `tests/test_mind2web_replay_eval.py`
- Test: `tests/test_run_qwen_mind2web_eval_script.py`

- [ ] **Step 1: Run focused regression checks**

Run: `python -m pytest tests/test_mind2web_replay_eval.py tests/test_run_qwen_mind2web_eval_script.py -q`
Expected: PASS

- [ ] **Step 2: Re-run the broader Mind2Web test set**

Run: `python -m pytest tests/test_mind2web_evolvingrl_style.py tests/test_mind2web_replay_eval.py tests/test_run_qwen_mind2web_eval_script.py -q`
Expected: PASS

- [ ] **Step 3: Summarize server usage**

```text
bash scripts/run_qwen_mind2web_eval.sh

Optional overrides:
POLICY_GPUS=0,1,2,3 POLICY_TP=4 POLICY_PORT=8000 LIMIT=100 \
  bash scripts/run_qwen_mind2web_eval.sh
```
