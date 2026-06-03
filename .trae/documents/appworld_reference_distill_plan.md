# AppWorld Reference Policy Distillation Pipeline Plan

## 概述
为 AppWorld 数据集生成 Step A (reference policy rollout) + Step B (view teacher labeling) 蒸馏数据，
与 ALFWorld 流程一致。

## 现有代码分析

### ALFWorld 参考流水线
- `scripts/evaluate_gpt_reference_policy_alfworld.py` — Step A: LLM 打参考策略，输出 JSONL 轨迹
- `scripts/generate_distill_from_reference_policy.py` — Step B: 从轨迹 JSONL 调用 view teacher 生成 q_T 标签
- `scripts/run_alfworld_reference_distill_pipeline.py` — 一键串联 Step A + B

### AppWorld 环境特点
- 使用 Ray Actor (`AppWorldWorker`)，每个 worker 连接一个外部端口上的 AppWorld 服务器
- `reset(task_id)` 返回任务指令文本作为 observation
- `step(code_string)` 执行 Python 代码，返回文本结果
- 通过 `env.evaluate()` 判断成败
- 没有 "admissible_commands"，LLM 需要自由生成 Python 代码
- 数据集分片: `train.txt`, `dev.txt`, `test_normal.txt`, `test_challenge.txt`
- 每个任务对应一个 `task_id`（如 `82e2fac_1`）

### 轨迹格式要求（与 ALFWorld 兼容）
```json
{
  "trajectory_id": "train_game0",
  "goal": "task instruction text",
  "split": "train",
  "game_index": 0,
  "task_id": "82e2fac_1",
  "task_type": "appworld",
  "steps": [
    {
      "observation": "initial instruction or current observation",
      "prompt": "full formatted prompt sent to LLM",
      "action": "executed code string",
      "raw_action": "raw LLM output",
      "model_output": "full LLM response",
      "result": "env observation after action",
      "reward": 0.0,
      "done": false,
      "won": false,
      "valid_action_tag": 1.0,
      "snapped_action": false
    }
  ],
  "won": false,
  "num_steps": 5
}
```

## 实施步骤

### Step 1: 创建 `scripts/evaluate_gpt_reference_policy_appworld.py`
这是 Step A 的脚本，负责用 LLM 在 AppWorld 环境中 rollout 参考策略。

**核心结构**（参照 `evaluate_gpt_reference_policy_alfworld.py`）：

1. **参数解析**:
   - `--appworld-data` (默认 `~/.cache/appworld`)
   - `--dataset` (默认 `train`，可选 `train|dev|test_normal|test_challenge`)
   - `--env-num` (并行环境数)
   - `--max-steps` (最大交互步数)
   - `--model`, `--base-url`, `--api-key-env`, `--temperature`, `--timeout` 等 LLM 参数
   - `--trajectory-out` (输出 JSONL)
   - `--metrics-out` (输出指标 JSON)
   - `--run-full-split` (覆盖整个数据集分批)
   - `--start-server-id` (端口起始偏移)

2. **环境构建**（不依赖 Ray Client/Manager，直接使用 `AppWorldEnvs`）:
   ```python
   from agent_system.environments.env_package.appworld.envs import (
       AppWorldEnvs, load_task_ids, load_available_ports
   )
   ```
   - 需要预启动 AppWorld 服务（提供 `appworld_ports.ports` 文件）
   - 使用 `AppWorldEnvs(dataset_name, max_interactions, seed, env_num, group_n=1, start_server_id, resources_per_worker)`

3. **LLM 策略**:
   - 参照 ALFWorld 的 `ReferencePolicy` 类
   - Prompt 使用与 `APPWORLD_TEMPLATE` / `APPWORLD_TEMPLATE_NO_HIS` 相同的格式
   - 从 LLM 输出中提取 `<code>...</code>` 标签内容作为 action
   - 不需要 `snap_to_admissible`，但需要验证 `<code>` 标签存在

4. **Rollout 循环**:
   - `reset()` → 获取初始观察（任务指令）
   - 每步：格式化 prompt → 调用 LLM → 提取代码 → 执行 → 记录结果
   - 记录格式与 ALFWorld JSONL 完全兼容

5. **分批覆盖**（`--run-full-split`）:
   - 类似 ALFWorld，按 `batch_span = env_num` 分批
   - 每批创建新的 AppWorldEnvs

### Step 2: 复用 `scripts/generate_distill_from_reference_policy.py`
Step B 完全复用现有脚本，只需传入 Step A 输出的 JSONL：
```bash
python scripts/generate_distill_from_reference_policy.py \
    --preset deepseek \
    --input data/memcompiler/reference_policy_appworld_train.jsonl \
    --output data/memcompiler/distill_appworld_train.pt \
    --output-jsonl data/memcompiler/distill_appworld_train.jsonl \
    --api-concurrency 32
```

### Step 3: 创建 `scripts/run_appworld_reference_distill_pipeline.py`（可选）
一键串联 Step A + B 的 wrapper 脚本，参照 `run_alfworld_reference_distill_pipeline.py`。

## 输出文件
- `data/memcompiler/reference_policy_appworld_train.jsonl` — 参考策略轨迹
- `data/memcompiler/reference_policy_appworld_train.partial.jsonl` — 进度检查点
- `logs/memcompiler/reference_policy_appworld_train_metrics.json` — 成功率指标
- `data/memcompiler/distill_appworld_train.pt` — 蒸馏数据（供 `train_memcompiler_view_planner.py` 使用）

## 前置条件
- AppWorld 服务必须预先启动，端口文件 `appworld_ports.ports` 存在
- `APPSWOLRD_DATA` 或 `--appworld-data` 指向正确的数据集路径
- EVM Lite (Ganache) 等依赖服务运行中