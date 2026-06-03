# Plan: 给 ActionEffect 的 attempt 标注 step；彻底去掉 EntityState 顶部 strip

## 目标

按你最新要求，这次只修前 2 个问题，不再管 ActionEffect 占比：

1. **ActionEffect** 里每条 `attempt` 后面标出对应的 `step`
2. **EntityState** 顶部 strip 彻底去掉

---

## 改动 1：ActionEffect 的 attempt 后面标 step

### 根因
当前 `ActionEffectRenderer._attempt_text()` 只显示：

```text
attempt 1 -> state_change: ...
```

位置：
[action_outcome_renderer.py:71-84](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/action_outcome_renderer.py#L71-L84)

而 extractor 早就把 `step` 存好了：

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

然后把字符串从：

```python
attempt {attempt_no} -> ...
```

改成：

```python
attempt {attempt_no} (step {display_step_label(step)}) -> ...
```

### 结果
从：

```text
attempt 1 -> state_change: desk 1.cd 1 -> visible
```

变成：

```text
attempt 1 (step 12) -> state_change: desk 1.cd 1 -> visible
```

---

## 改动 2：EntityState 顶部 strip 彻底去掉

### 当前情况
虽然 `compiler.py` 已经不再给 EntityState 注入 `_recent_events`，但 `EntityStateRenderer` 仍然保留了 strip 渲染逻辑：

- [state_table_renderer.py:204-211](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/state_table_renderer.py#L204-L211)

```python
strip_h = self._recent_event_strip_height(data, canvas_w)
...
if strip_h:
    y = self._draw_recent_event_strip_into(draw, data, canvas_w, y)
```

这意味着：
- 如果未来哪处代码又把 `_recent_events` 塞进 `summary`
- EntityState 顶部仍可能再次出现条带

### 修改方案
**文件**: `agent_system/view_compiler/renderers/state_table_renderer.py`

把 strip 相关逻辑彻底删掉：

#### 删除
- `strip_h = self._recent_event_strip_height(...)`
- `total_h` 中的 `strip_h`
- `if strip_h: ... _draw_recent_event_strip_into(...)`
- `img.info["recent_event_strip_count"] = ...`

#### 保留
EntityState renderer 只渲染：
- header
- state rows
- footer

### 结果
不管 `summary` 里有没有 `_recent_events`：
- EntityState 图上面都不会再有 strip

---

## 涉及文件

| 文件 | 改动 |
|------|------|
| `agent_system/view_compiler/renderers/action_outcome_renderer.py` | 给 `attempt N` 增加 `(step K)` 标注 |
| `agent_system/view_compiler/renderers/state_table_renderer.py` | 彻底删除顶部 strip 绘制逻辑 |

---

## 验证

### 验证 1：ActionEffect attempt 显示 step
构造一个 attempt，确认输出为：

```text
attempt 1 (step 12) -> ...
```

### 验证 2：EntityState 顶部 strip 永久消失
即使手动给 `summary["_recent_events"]` 塞值，`EntityStateRenderer.render()` 也不会再绘制顶部条带。
