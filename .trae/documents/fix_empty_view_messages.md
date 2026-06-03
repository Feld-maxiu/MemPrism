# Plan: 修复空视图误导模型的提示文案

## 问题

当对时间窗口内的事件按 `outcome_filter`（如 `STATE_UPDATE`, `NO_OBSERVED_CHANGE`, `EXCEPTION`）过滤后没有事件匹配时，四个视图渲染器当前显示的空消息不反映过滤上下文，容易误导 VL 模型。

### 当前的 4 条空消息

| 视图 | 当前消息 | 误导性 |
|---|---|---|
| EntityState | `"No state changes to show."` | 模型会以为**完全没有**状态变化，实际上可能只是 STATE_UPDATE 过滤无结果 |
| ActionEffect | `"No action outcomes to show."` | 暗示没有任何 action outcome，其实可能是过滤条件太窄 |
| TemporalTrace | `"No events to show."` | 暗示没有任何事件 |
| CausalChain | `"No linked events to show."` | 暗示没有依赖链 |

### 根因

- `compiler.py` 在 extract 之后没有把 `view_action.scope` 的 `outcome_filter` 和 `time_window` 信息传递给 `IntermediateStruct`
- 渲染器只能盲猜空视图的原因，无法生成上下文感知的消息

---

## 修改方案

### 总体思路

1. 在 `compiler.py` 的 `compile()` 方法中，extract 之后把 `outcome_filter` 和 `time_window` 注入到 `data.summary`
2. 在 `render()` 中，检测 `summary` 中的上下文，生成带时间窗口和过滤条件的空消息

### 变更的文件

共 6 个文件：
- `compiler.py`（注入上下文）
- `renderers/base.py`（新增 `_empty_message` 静态方法）
- 四个 renderer 文件（消费上下文生成消息）

---

## 步骤 1: `compiler.py` — 注入 outcome_filter 和 time_window

**位置**: [compiler.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/compiler.py) line 326 之后，即 `extractor.extract(...)` 之后

**改动**: 加两行

```python
data.summary["outcome_filter"] = str(view_action.scope.outcome_filter)
data.summary["time_window"] = str(view_action.scope.time_window)
```

`TimeWindow.__str__` 返回 `"k1"`, `"k2"`, `"all"`。`OutcomeFilter.__str__` 返回 `"all"`, `"exception"`, `"state_update"`, `"no_observed_change"`。

TimeWindow 对应的实际步数在 [view_types.py L54-57](file:///home/Administrator/memcompiler/agent_system/view_compiler/view_types.py#L54-L57)：K1 → 6 steps, K2 → 10 steps, ALL → 无限制。

---

## 步骤 2: `renderers/base.py` — 新增 `_empty_message` 静态方法

在 `BaseRenderer` 类中新增一个静态方法，位置放在 `COLOR_*` 常量之后即可：

```python
@staticmethod
def _empty_message(data, default_msg: str) -> str:
    """Build filter-aware empty view message."""
    outcome_filter = str(data.summary.get("outcome_filter", "all"))
    time_window = str(data.summary.get("time_window", "all"))
    
    _STEPS = {"k1": "6", "k2": "10"}
    steps = _STEPS.get(time_window)
    window_text = f"recent {steps} steps" if steps else "all steps"
    
    if outcome_filter == "all":
        return f"{default_msg} ({window_text})"
    return f"No {outcome_filter} events in {window_text}."
```

---

## 步骤 3: 四个 Renderer — 更新 `render()` 的空消息

每个 renderer 的 `render()` 方法开头已经检查 `if not entries:`，然后调用 `_empty_view(msg)`。  
只需把静态字符串替换为 `BaseRenderer._empty_message(data, ...)` 调用。

| 文件 | 当前调用 | 改为 |
|---|---|---|
| [state_table_renderer.py L133](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/state_table_renderer.py#L133) | `self._empty_view("No state changes to show.")` | `self._empty_view(self._empty_message(data, "No state changes to show."))` |
| [action_outcome_renderer.py L148](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/action_outcome_renderer.py#L148) | `self._empty_view("No action outcomes to show.")` | 同上模式 |
| [timeline_renderer.py L51](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/timeline_renderer.py#L51) | `self._empty_view("No events to show.")` | 同上模式 |
| [causal_chain_renderer.py L51](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/causal_chain_renderer.py#L51) | `self._empty_view("No linked events to show.")` | 同上模式 |

---

## 效果示例

| time_window | outcome_filter | 新消息 |
|---|---|---|
| K1 (6 steps) | ALL | `"No state changes to show. (recent 6 steps)"` |
| K1 (6 steps) | STATE_UPDATE | `"No state_update events in recent 6 steps."` |
| K2 (10 steps) | NO_OBSERVED_CHANGE | `"No no_observed_change events in recent 10 steps."` |
| ALL | STATE_UPDATE | `"No state_update events in all steps."` |
| ALL | ALL | `"No state changes to show. (all steps)"` |

这样模型看到空视图时就知道具体是因为"最近 N 步内没有匹配该过滤条件的事件"，不会误以为全局没有状态变化。

---

## 步骤 4: 语法检查

对修改的所有文件进行 Python 语法检查。

---

## 修改文件清单

| 文件 | 改动类型 | 说明 |
|---|---|---|
| `compiler.py` | +2 行 | extract 后注入 `outcome_filter` 和 `time_window` 到 summary |
| `renderers/base.py` | +12 行 | 新增 `_empty_message` 静态方法 |
| `renderers/state_table_renderer.py` | 改 1 行 | 空消息改为调用 `_empty_message` |
| `renderers/action_outcome_renderer.py` | 改 1 行 | 同上 |
| `renderers/timeline_renderer.py` | 改 1 行 | 同上 |
| `renderers/causal_chain_renderer.py` | 改 1 行 | 同上 |
| `extractors/*` | 无改动 | — |
