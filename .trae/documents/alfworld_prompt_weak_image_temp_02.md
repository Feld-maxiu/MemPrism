# Plan: 任务策略 Prompt 改为弱解释图片 + 默认 temperature 改为 0.2

## 目标

做两件事：

1. 把 ALFWorld 任务策略 prompt 改成你给的那种更朴素的版本：
   - 不再显式解释图片的结构
   - 不再解释 `state_update` / `no_observed_change` / `unproductive_repeat` 等标签
   - 只告诉模型：这张图展示了最近若干 observation 和 action，让模型自己去揣测图片
2. 把 `bash scripts/run_eval_with_vllm.sh ...` 这条评估链路里的**默认 policy temperature 改成 0.2**

---

## 你的思路我怎么看

### 优点
这种 prompt 更接近“少提示、让模型自己读图”，有两个潜在好处：

1. **减少 prompt 对图片语义的过拟合约束**
   现在 prompt 明确告诉了模型：
   - upper 是 recent trace
   - lower 是 key/value chain
   - same value repeated = stalled
   - 一堆标签含义

   这些解释虽然有帮助，但也可能让模型过度依赖文字说明，而不是真正去看图。

2. **让 prompt 更短，注意力更集中**
   现在 prompt 在 [evaluate_memcompiler_planner_alfworld.py](file:///home/Administrator/memcompiler/scripts/evaluate_memcompiler_planner_alfworld.py#L277-L323) 大约 180 words。
   你给的版本更像“图像 + 当前 observation + admissible actions + 输出格式”，会更轻。

### 风险
但也有明显风险：

1. **图片不是自然图片，而是结构化文字图**
   这类图像的语义并不总是能被 VLM 自发稳定理解。
   特别是：
   - 上半 recent trace
   - 下半 TemporalTrace / EntityState
   - 各种标签颜色和 outcome 文本

   如果完全不解释，模型可能只会把图片当成一大块 OCR 文本，而不一定理解你的设计意图。

2. **下半部分不是固定格式**
   现在下半图有时是 TemporalTrace，有时是 EntityState，有时条目很多，有时很少。完全不解释，模型读法会更不稳定。

### 我的建议
我认为可以这样折中：

- **采用你想要的“弱解释 prompt”主风格**
- 但保留一句极轻量的引导：
  > The image shows recent interaction history and memory relevant to the task.

这样既不过度解释，也不完全放飞。

---

## 改动 1：修改任务策略 prompt

**文件**: `scripts/evaluate_memcompiler_planner_alfworld.py`

**函数**: [build_view_prompt()](file:///home/Administrator/memcompiler/scripts/evaluate_memcompiler_planner_alfworld.py#L277-L323)

### 当前 prompt 风格
当前版本会：
- 显式解释图片 upper/lower panel
- 显式解释 5 个 label
- 用 React 范式 Observe / Think / Act 引导

### 改成的目标风格
改成接近你给的模板：

```python
prompt = f"""<image>
You are an expert agent operating in the ALFRED embodied Environment. Your task is to:
{goal}
Prior to this step, you have already taken {step_count} step(s). The provided
image shows the most recent {recent_trace_steps} observations and the corresponding actions you took.
You are now at step {current_step} and your current observation is:
{observation}
Your admissible actions of the current situation are:
[{', '.join(admissible)}]

Now it's your turn to take an action. You should first reason step-by-step about the current situation.
This reasoning process MUST be enclosed within <think></think> tags.
Once you've finished your reasoning, you should choose an admissible action for the current step
and present it within <action></action> tags.
"""
```

---

## 改动 2：默认 temperature 改成 0.2

### 真正需要改的地方
虽然你说的是：

```bash
bash scripts/run_eval_with_vllm.sh ...
```

但 `run_eval_with_vllm.sh` 本身**没有直接写 temperature**。它只是调用：

```bash
python scripts/evaluate_memcompiler_planner_alfworld.py ...
```

真正的默认值在：
[parse_args()](file:///home/Administrator/memcompiler/scripts/evaluate_memcompiler_planner_alfworld.py#L103-L107)

### 当前

```python
parser.add_argument("--temperature", type=float, default=0.0)
```

### 修改后

```python
parser.add_argument("--temperature", type=float, default=0.2)
```

这样：
- 你不显式传 `--temperature` 时，默认就是 0.2
- `run_eval_with_vllm.sh` 这条命令链路自然也会变成 0.2

### 可选增强（不一定做）
如果你想让 shell 脚本里更直观，也可以额外在 `run_eval_with_vllm.sh` 里显式加：

```bash
--temperature 0.2
```

但这不是必须；只改评估脚本默认值已经足够让这条 bash 命令生效。

---

## 我建议的最终实现

### prompt 部分
我建议不要完全照搬你给的文本，而是做一个**最小改动版**：

```python
prompt = f"""<image>
You are an expert agent operating in the ALFRED embodied Environment.
Your task is to: {goal}
Prior to this step, you have already taken {step_count} step(s).
The provided image shows recent interaction history relevant to this task.
You are now at step {current_step} and your current observation is: {observation}
Your admissible actions of the current situation are: [{', '.join(admissible)}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation.
This reasoning process MUST be enclosed within <think></think> tags.
Once you've finished your reasoning, you should choose an admissible action
for the current step and present it within <action></action> tags.
Return nothing outside those tags.
"""
```

和你原意一致，但避免把图片强绑定成“最近 N observations and actions”，因为实际上下半图不总是严格那种格式。

---

## 涉及文件

| 文件 | 改动 |
|------|------|
| `scripts/evaluate_memcompiler_planner_alfworld.py` | 重写 `build_view_prompt()`；将 `--temperature` 默认值从 0.0 改为 0.2 |
| `scripts/run_eval_with_vllm.sh` | **可选**：显式补 `--temperature 0.2`，但不是必须 |

---

## 验证

### 验证 1：prompt 文本
读取 `build_view_prompt()` 输出，确认：
- 不再出现 `Memory Image` 解释段
- 不再出现 `state_update` / `unproductive_repeat` 等标签说明
- 使用 `<image>` 开头

### 验证 2：默认 temperature
运行：

```bash
python scripts/evaluate_memcompiler_planner_alfworld.py --help
```

确认 `--temperature` 默认值显示为 `0.2`。
