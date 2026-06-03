# Plan: 最近 4 步文本移出图片，放入 prompt；TemporalTrace 去掉 unproductive_repeat 展示

## 目标

做两件事：

1. **最近 4 步 raw 文本 history 不再渲染到图片里**
   - 图片只保留光学视图（optical view）
   - 最近 4 步 observation / action / result 改写到任务策略的文本 prompt 中

2. **TemporalTrace 去掉 `unproductive_repeat` 这个展示 outcome**
   - outcome 只显示结构化事件自己的那几个 `OutcomeType`
   - 也就是只显示：
     - `exception`
     - `state_update`
     - `no_observed_change`
   - 不再把 tags 里的 `unproductive_repeat` 提升成优先展示 outcome

---

## 我对你这个改动的理解

你现在要的是更清晰的职责分离：

- **图片**：只承载 optical view
- **文本 prompt**：承载最近 4 步的明确文字 history
- **TemporalTrace outcome**：只反映结构化事件本体，不再混入额外的 `unproductive_repeat` 展示语义

我认为这个方向是合理的，因为：

1. 图片里叠 recent trace 会导致视觉拥挤，而且上面那块本质上就是纯文本，不如直接放 prompt
2. `unproductive_repeat` 本来是 tags/展示层概念，不是 `OutcomeType` 本体；你现在想让 TemporalTrace 更“干净”，只显示结构化 outcome，是一致的

---

## 改动 1：不再把 recent trace 文本叠到图片上

**文件**: `scripts/evaluate_memcompiler_planner_alfworld.py`

**函数**: [render_planner_view()](file:///home/Administrator/memcompiler/scripts/evaluate_memcompiler_planner_alfworld.py#L216-L267)

### 当前逻辑

现在会在 `recent_trace_steps > 0` 时：

1. 调 `build_recent_trace_records(...)`
2. 调 `render_recent_trace_image(...)`
3. 调 `stack_recent_trace_on_view(trace_img, image)`

也就是这段：

```python
if recent_trace_steps > 0:
    recent_records = build_recent_trace_records(...)
    if recent_records:
        trace_img = render_recent_trace_image(recent_records, width=image.width)
        if trace_img is not None:
            trace_size = trace_img.size
            image = stack_recent_trace_on_view(trace_img, image)
```

### 修改后

删除整段 recent trace image 叠图逻辑，保留：

```python
image = compiler.compile(...)
original_size = image.size
original_info = dict(image.info)
trace_size = None
```

也就是说：
- 图片只来自 `compiler.compile()` 的光学视图
- 不再附加最近 4 步 raw 文本块

### 对 metadata 的影响

`trace_size` 会始终是 `None`，`collect_image_metadata(...)` 仍可保留，但不会再有 stacked trace 的尺寸。

---

## 改动 2：把最近 4 步 raw 文本 history 放进 prompt

**文件**: `scripts/evaluate_memcompiler_planner_alfworld.py`

**函数**: [build_view_prompt()](file:///home/Administrator/memcompiler/scripts/evaluate_memcompiler_planner_alfworld.py#L277-L296)

### 当前 prompt
当前 prompt 已经是弱解释版：

```text
<image>
You are an expert agent...
The provided image shows recent interaction history relevant to this task.
...
```

但它没有把最近 4 步 observation/action/result 明确写进 prompt。

### 修改后
在 `build_view_prompt()` 内部调用：

```python
recent_records = build_recent_trace_records(
    history_steps or [],
    current_step=len(history_steps) if history_steps else 0,
    step_count=recent_trace_steps,
    observation_keys=("observation", "o_t"),
    action_keys=("action", "raw_action", "a_t", "reference_next_action"),
    result_keys=("result", "y_t"),
    field_labels=("observation", "action", "result"),
    observation_limit=2048,
    action_limit=512,
    result_limit=1024,
)
```

然后把 records 组装成纯文本块，例如：

```text
Recent interaction history:
[4 steps ago]
observation: ...
action: ...
result: ...

[3 steps ago]
observation: ...
action: ...
result: ...
...
```

最终 prompt 结构变成：

```text
<image>
You are an expert agent operating in the ALFRED embodied Environment.
Your task is to: {goal}
Prior to this step, you have already taken {step_count} step(s).

Recent interaction history:
{recent_history_text}

You are now at step {current_step} and your current observation is: {observation}
Your admissible actions of the current situation are: [{admissible_actions}].

The image provides an optical view relevant to this task.

Now it's your turn to take an action.
...
```

### 为什么这样改更合理
因为：
- 最近 4 步 raw trace 本质就是文本，直接放 prompt 更清楚
- 图片里只保留 optical view，避免一张图两种信息源打架
- 模型可以同时利用：
  - prompt 里的明确近程 history
  - 图片里的 optical 压缩记忆

---

## 改动 3：TemporalTrace 不再显示 `unproductive_repeat`

**文件**: `agent_system/view_compiler/renderers/base.py`

**函数**: [outcome_label()](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/base.py#L119-L147)

### 当前逻辑

当前 `outcome_label()` 优先级是：

```python
if "unproductive_repeat" in tag_parts or "unproductive_repeat" in parts:
    return "unproductive_repeat"
if "success" in tag_parts or "success" in parts:
    return "success"
if "exception" in parts:
    return "exception"
if "state_update" in parts or "state_change" in parts:
    return "state_update"
if "no_observed_change" in parts ...:
    return "no_observed_change"
```

现在 `success` 之前已经被你删掉了，但 `unproductive_repeat` 仍然会覆盖真实 outcome。

### 修改后

去掉 `unproductive_repeat` 这一层优先级，改成只看结构化 outcome：

```python
if "exception" in parts:
    return "exception"
if "state_update" in parts or "state_change" in parts:
    return "state_update"
if "no_observed_change" in parts or "no_change" in parts or "nochange" in parts:
    return "no_observed_change"
return raw or "unknown"
```

### 结果

TemporalTrace 中原本像：

```text
outcome: unproductive_repeat
```

会变成：

```text
outcome: no_observed_change
```

或者：

```text
outcome: state_update
```

取决于结构化事件真实的 `outcome_type`。

这正符合你说的：

> “现实 outcome type 完全显示为结构化事件的那几个 outcometype”

---

## 改完后的整体效果

### 图片
只剩下 optical view，不再有顶部最近 4 步大文本块。

### prompt
会包含最近 4 步明确文本 history，例如：

```text
Recent interaction history:
[4 steps ago]
observation: ...
action: ...
result: ...
...
```

### TemporalTrace
之前：

```text
Step 30 | action: examine spraybottle 2 | outcome: unproductive_repeat | changes: -
```

之后：

```text
Step 30 | action: examine spraybottle 2 | outcome: no_observed_change | changes: -
```

---

## 涉及文件

| 文件 | 改动 |
|------|------|
| `scripts/evaluate_memcompiler_planner_alfworld.py` | `render_planner_view()` 去掉 recent trace 叠图；`build_view_prompt()` 加入最近 4 步文本 history |
| `agent_system/view_compiler/renderers/base.py` | `outcome_label()` 去掉 `unproductive_repeat` 的展示优先级 |

---

## 验证

### 验证 1：图片不再拼接 recent trace
检查 `render_planner_view()` 输出的 `trace_size` 为 `None`，最终图像高度不再包含 stacked trace。

### 验证 2：prompt 中出现 recent history 文本
调用 `build_view_prompt()`，确认输出里包含：
- `Recent interaction history:`
- 最近若干步的 `observation/action/result`

### 验证 3：TemporalTrace outcome 不再显示 `unproductive_repeat`
构造一个带 `tags=["unproductive_repeat"]` 但 `outcome_type=no_observed_change` 的 entry，验证 `outcome_label(...) == "no_observed_change"`。
