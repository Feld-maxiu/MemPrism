# Plan: ActionEffect 标注 attempt 对应 step、减少卡片数量、彻底移除 EntityState 顶部 strip

## 目标

按你这次的 3 个点来处理：

1. `ActionEffect` 中每个 `attempt` 后面明确标出对应的 `step`
   - 例如：`attempt 1 (step 12) -> ...`
2. 解决“现在 actionoutcome 视图这么多”的问题
   - 这是当前代码保留过多 group 导致的
   - 直接减少最大显示条数
3. 彻底去掉 `EntityState` 顶部 strip
   - 即使别的地方再传 `_recent_events`，也不再渲染出来

---

## 问题 1：attempt 旁边标 step

### 根因
现在 `ActionEffectRenderer._attempt_text()` 只显示：

```text
attempt 1 -> ...
```

位置在：
[action_outcome_renderer.py:71-84](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/action_outcome_renderer.py#L71-L84)

而 step 其实已经在 extractor 里保存了：

- [action_outcome.py:173-183](file:///home/Administrator/memcompiler/agent_system/view_compiler/extractors/action_outcome.py#L173-L183)

每个 attempt 都有：

```python
"step": step
```

### 修改方案
**文件**: `agent_system/view_compiler/renderers/action_outcome_renderer.py`

在 `_attempt_text()` 中加入：

```python
step = attempt.get("step", "?")
```

然后把返回字符串从：

```python
attempt {attempt_no} -> ...
```

改成：

```python
attempt {attempt_no} (step {display_step_label(step)}) -> ...
```

### 改后效果
例如：

```text
attempt 1 (step 12) -> state_change: desk 1.cd 1 -> visible
```

---

## 问题 2：为什么 actionoutcome 这么多

### 根因
这是当前代码设计造成的，不是单纯数据偶发。

#### 当前最多显示 12 个 group
位置：
[action_outcome_renderer.py:45-47](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/action_outcome_renderer.py#L45-L47)

```python
view_type = "action_effect"
max_entries = 12
```

#### 当前排序优先保留“问题组”和“多尝试组”
位置：
[action_outcome_renderer.py:101-118](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/action_outcome_renderer.py#L101-L118)

所以：
- attempt > 1 的 group
- no change 的 group
- exception 的 group

都会优先进入前 12 个。

### 你的诉求
你说“现在怎么这么多”，这说明当前 12 对你来说还是太多。

### 修改方案
**文件**: `agent_system/view_compiler/renderers/action_outcome_renderer.py`

把：

```python
max_entries = 12
```

改成：

```python
max_entries = 8
```

### 为什么这是最直接的修法
因为：
- 不用重写 extractor 分组逻辑
- 不改变 attempt 内容
- 只是让画面更收敛
- 对 VLM 可读性更友好

如果后面你还嫌多，再继续降到 6 也很方便。

---

## 问题 3：EntityState 上面还是有图

### 根因判断
当前代码里，`compiler.py` 已经不再给 EntityState 注入 `_recent_events`：

- [compiler.py:247-255](file:///home/Administrator/memcompiler/agent_system/view_compiler/compiler.py#L247-L255)

所以如果你还在某张图里看到顶部 strip，通常有两种可能：

1. 那张图是旧代码生成的旧结果
2. renderer 本身仍然保留了“只要 summary 里有 `_recent_events` 就画”的逻辑

现在第二点确实存在：

- [state_table_renderer.py:204-211](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/state_table_renderer.py#L204-L211)

```python
strip_h = self._recent_event_strip_height(data, canvas_w)
...
if strip_h:
    y = self._draw_recent_event_strip_into(draw, data, canvas_w, y)
```

### 修改方案
**文件**: `agent_system/view_compiler/renderers/state_table_renderer.py`

把与 strip 相关的逻辑彻底去掉：

#### 当前

```python
strip_h = self._recent_event_strip_height(data, canvas_w)
total_h = self.header_height + strip_h + (8 if strip_h else 0) + rows_h + ...
...
if strip_h:
    y = self._draw_recent_event_strip_into(...)
    y += 8
```

#### 修改后

```python
total_h = self.header_height + rows_h + self.default_padding + 24
...
y = self._draw_header(draw, "", data.labels, canvas_w)
```

也就是：
- 不再计算 `strip_h`
- 不再绘制 `_recent_events`
- 不再设置 `recent_event_strip_count`

### 结果
EntityState renderer 将彻底只画：
- header
- state rows
- footer

哪怕未来别处又塞进 `_recent_events`，它也不会显示出来。

---

## 涉及文件

| 文件 | 改动 |
|------|------|
| `agent_system/view_compiler/renderers/action_outcome_renderer.py` | attempt 文本加 `(step N)`；`max_entries` 从 12 改为 8 |
| `agent_system/view_compiler/renderers/state_table_renderer.py` | 彻底删除顶部 recent strip 绘制逻辑 |

---

## 验证

### 验证 1：ActionEffect attempt 带 step
构造一个带 `step=12` 的 attempt，确认渲染文本里是：

```text
attempt 1 (step 12) -> ...
```

### 验证 2：ActionEffect 最多显示 8 个 group
确认：

```python
ActionEffectRenderer.max_entries == 8
```

### 验证 3：EntityState 顶部 strip 永久消失
即使手动在 `data.summary["_recent_events"]` 塞值，`EntityStateRenderer.render()` 也不会再绘制顶部条带。
