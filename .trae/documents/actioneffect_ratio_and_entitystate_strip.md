# Plan: ActionEffect 标注 step、彻底移除 EntityState 顶部 strip、排查 view planner 偏向 ActionEffect 的原因

## 目标

这次不改 `max_entries`，因为你强调的问题不是“单张图里显示太多条”，而是：

> 当前整体视图选择里，ActionOutcome / ActionEffect 的占比明显过高。

所以计划改成 3 件事：

1. **ActionEffect 的每条 attempt 标出对应 step**
2. **彻底移除 EntityState 顶部 strip**
3. **排查并定位 view planner 为什么偏向选择 ActionEffect**

---

## 先澄清：你说的“actionoutcome 现在怎么这么多”是什么意思

你刚才补充说：

> 不是让你改 max_entries，我的意思是当前视图占比中 action outcome 特别多

这意味着你的问题不是：
- 一张 ActionEffect 图里显示 12 个 group 太多

而是：
- **整个 rollout/整个数据集里，planner 选中 `ActionEffect` 这个 view type 的频率过高**

这和 renderer 的 `max_entries` 无关，而更可能和：
- view action space 的设计
- teacher distribution
- distillation 数据分布
- planner 模型偏置
有关。

---

## 改动 1：ActionEffect 的 attempt 标注 step

### 根因
当前 `ActionEffectRenderer._attempt_text()` 只显示：

```text
attempt 1 -> state_change: ...
```

位置：
[action_outcome_renderer.py:71-84](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/action_outcome_renderer.py#L71-L84)

而 extractor 早就把 step 保存下来了：

- [action_outcome.py:173-183](file:///home/Administrator/memcompiler/agent_system/view_compiler/extractors/action_outcome.py#L173-L183)

```python
"step": step,
```

### 修改方案
**文件**: `agent_system/view_compiler/renderers/action_outcome_renderer.py`

在 `_attempt_text()` 中加入：

```python
step = attempt.get("step", "?")
```

然后把输出改成：

```text
attempt 1 (step 12) -> ...
```

### 效果
例如从：

```text
attempt 1 -> state_change: desk 1.cd 1 -> visible
```

变成：

```text
attempt 1 (step 12) -> state_change: desk 1.cd 1 -> visible
```

---

## 改动 2：彻底移除 EntityState 顶部 strip

### 当前情况
虽然 `compiler.py` 已经不再给 EntityState 注入 `_recent_events`，但 renderer 本身还保留了“如果有 `_recent_events` 就画 strip”的逻辑：

- [state_table_renderer.py:204-211](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/state_table_renderer.py#L204-L211)

```python
strip_h = self._recent_event_strip_height(data, canvas_w)
...
if strip_h:
    y = self._draw_recent_event_strip_into(draw, data, canvas_w, y)
```

这意味着：
- 如果未来别处又把 `_recent_events` 塞进 `summary`
- EntityState 顶部仍然可能再次出现 strip

### 修改方案
**文件**: `agent_system/view_compiler/renderers/state_table_renderer.py`

彻底删除 strip 相关逻辑：
- 不再计算 `strip_h`
- 不再把 `strip_h` 加入 `total_h`
- 不再调用 `_draw_recent_event_strip_into(...)`
- 不再设置 `recent_event_strip_count`

### 结果
EntityState 将永远只渲染：
- header
- key/value rows
- footer

不会再有顶部 TemporalTrace 风格条带。

---

## 改动 3：排查为什么 planner 这么偏向 ActionEffect

### 根因方向
这个问题不是 renderer 的问题，而是 view planner / teacher / 数据分布层面的问题。

### 从代码上看，view action space 本身是均匀展开的
位置：
[view_types.py:156-169](file:///home/Administrator/memcompiler/agent_system/view_compiler/view_types.py#L156-L169)

```python
for vt in ViewType:
    for tw in TimeWindow:
        for of in OutcomeFilter:
            for gr in Granularity:
```

4 个 view type：
- TemporalTrace
- ActionEffect
- EntityState
- DependencyChain

理论上动作空间大小是均匀的，并没有在 action space 上额外偏向 ActionEffect。

### 所以偏向的来源更可能在这里
1. **teacher / distill 数据本身偏向 ActionEffect**
2. **planner 模型学出的分布偏向 ActionEffect**
3. **评估时观测特征在很多状态下把 ActionEffect 打成最大 logit**

### 实现方案（这一步先做只读诊断，不立即改训练代码）

需要排查：

#### A. 训练/评估里记录的 `view_action_distribution`
位置：
[evaluate_memcompiler_planner_alfworld.py:342-357](file:///home/Administrator/memcompiler/scripts/evaluate_memcompiler_planner_alfworld.py#L342-L357)

这里 metrics 会输出：

```python
"view_action_distribution": dict(view_action_counts.most_common())
```

需要检查：
- 当前 metrics 文件里 `ActionEffect` 相关 action 占多少
- 是不是集中在某几个 window/filter/granularity 组合

#### B. distillation data 的 teacher 分布
训练脚本入口：
[train_memcompiler_view_planner.py](file:///home/Administrator/memcompiler/scripts/train_memcompiler_view_planner.py)

需要检查 teacher/dataset 是否在 `q_T` 上本来就强推 ActionEffect。

#### C. planner 输出 head 是否有类型级偏置
需要看：
- ActionEffect 是否在多个 seed / 多个 checkpoint 上都高占比
- 如果是，那偏置可能来自 teacher supervision

### 这一步的交付目标
本轮计划里，这一步先做**代码和数据链路诊断**，给出结论：

- 到底是 action space 设计问题
- teacher 分布问题
- 还是 planner checkpoint 本身学偏了

只有定位清楚之后，才决定后续要不要：
- 改 distill 数据
- 改 teacher 生成策略
- 改 planner 训练损失/正则
- 改 inference 时的 type-level rebalance

---

## 涉及文件

| 文件 | 改动 |
|------|------|
| `agent_system/view_compiler/renderers/action_outcome_renderer.py` | `attempt N` 后增加 `(step K)` |
| `agent_system/view_compiler/renderers/state_table_renderer.py` | 彻底删除顶部 strip 绘制逻辑 |
| `scripts/evaluate_memcompiler_planner_alfworld.py` / metrics 结果 | 只读分析 ActionEffect 占比来源 |
| `scripts/train_memcompiler_view_planner.py` / distill 数据 | 只读分析 teacher / planner 偏向来源 |

---

## 验证

### 验证 1：ActionEffect attempt 显示 step
确认渲染文本是：

```text
attempt 1 (step 12) -> ...
```

### 验证 2：EntityState 顶部 strip 永久消失
即使手动给 `summary["_recent_events"]` 塞值，`EntityStateRenderer.render()` 也不再绘制顶部条带。

### 验证 3：诊断 ActionEffect 占比来源
输出一份结论，说明当前 ActionEffect 占比高究竟是：
- teacher 分布偏置
- planner checkpoint 偏置
- 还是数据集状态分布导致。
