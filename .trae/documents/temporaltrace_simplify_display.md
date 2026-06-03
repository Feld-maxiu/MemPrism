# Plan: ALFWorld Agent Prompt 精简优化 + React 范式

## 目标

修改 `build_view_prompt()` 中的 prompt，做到：

1. 引入 React（Reasoning + Acting）范式，引导模型 Observe → Think → Act
2. 精简——砍掉冗余，每个字都有用
3. 准确——匹配当前渲染行为（裸 key、不压缩重复值、5 个 outcome 标签）
4. 引导注意力到图中

## 只有一处改动

**文件**: `scripts/evaluate_memcompiler_planner_alfworld.py`
**位置**: `build_view_prompt()` 函数（第 291-344 行）

***

## 改动后的完整函数

```python
def build_view_prompt(goal: str, observation: str, admissible: Sequence[str],
                      recent_trace_steps: int,
                      history_steps: Optional[Sequence[Dict[str, Any]]] = None) -> str:
    step_count = len(history_steps) if history_steps else 0
    current_step = step_count + 1
    command_lines = [
        f"{make_command_label(idx)}. {cmd}"
        for idx, cmd in enumerate(admissible)
    ]
    commands_text = "\n".join(command_lines)

    if recent_trace_steps > 0:
        image_guide = (
            "## Memory Image\n"
            f"Upper: full text of the last {recent_trace_steps} step(s).\n"
            "Lower: tracked state keys with value chains (key: v1 -> v2 -> ...). "
            "Same value repeated = stalled. New value = progress.\n"
            "Per-step labels: `success` = task entity appeared; `state_update` = value changed; "
            "`no_observed_change` = nothing changed; `unproductive_repeat` = 3+ repeats; "
            "`exception` = error.\n"
            "When the image conflicts with the text below, trust the text."
        )
    else:
        image_guide = (
            "## Memory Image\n"
            "Compressed interaction history. Text below is authoritative."
        )

    prompt = f"""You operate in the ALFRED embodied environment using a React loop: observe the current state and memory image, reason about what to do, then act by choosing one admissible action.

## Task Goal
{goal}

## State
Step {current_step} of 50. Current observation:
{observation}

## Admissible Actions
{commands_text}

{image_guide}

Now run one React cycle:
- **Observe**: read the Task Goal, the current observation, the admissible actions, and the Memory Image.
- **Think**: reason step by step inside <think>...</think>. Consider what you have tried, what worked, what stalled,
  and what the task still needs.
- **Act**: choose exactly one admissible action and output it inside <action>...</action>.
Return nothing outside those tags."""
    return prompt
```

***

## 改动对照

| 维度                  | 旧                                                                              | 新                                                               |
| ------------------- | ------------------------------------------------------------------------------ | --------------------------------------------------------------- |
| 角色定义                | "expert agent operating in..."                                                 | "You operate in ... using a React loop: observe → reason → act" |
| 步骤描述                | "Prior to this step, you have already taken N step(s). You are now at step M." | "Step N of 50."                                                 |
| Current Observation | 独立 section                                                                     | 合入 State section                                                |
| image\_guide 标题     | "Optical Memory Image"                                                         | "Memory Image"                                                  |
| image\_guide 描述     | 7 行，含 "validated deltas"、"entity key" 等过时说法                                    | 5 行，key:v1→v2 格式 + 全部 5 个标签一句话                                  |
| outcome\_legend     | 独立 4 行，只解释 2 个标签                                                               | **删除**，合并到 image\_guide 一句话                                     |
| 指令段                 | 6 个句子，"first reason... then check... once finished..."                         | 3 个 bullet：Observe / Think / Act                                |
| 总行数                 | \~25 行有效 prompt                                                                | \~20 行                                                          |
| 总字数                 | \~280 words                                                                    | \~180 words                                                     |

***

## React 范式的体现

| React 阶段    | Prompt 中的对应                                                                                 |
| ----------- | ------------------------------------------------------------------------------------------- |
| **Observe** | "read the Task Goal, the current observation, the admissible actions, and the Memory Image" |
| **Think**   | "reason step by step inside \<think>...\</think>"                                           |
| **Act**     | "choose exactly one admissible action inside \<action>...\</action>"                        |

***

## 涉及文件

| 文件                                                 | 改动                           |
| -------------------------------------------------- | ---------------------------- |
| `scripts/evaluate_memcompiler_planner_alfworld.py` | 重写 `build_view_prompt()` 函数体 |

