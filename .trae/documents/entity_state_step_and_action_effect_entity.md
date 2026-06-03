# Plan: EntityState 加 step 标记 + ActionEffect change 去掉 entity 前缀

## 需求

1. **EntityState**: 每个状态值后面加 step 标记，例如 `location: drawer1 (step2) → safe 1 (step4)`
2. **ActionEffect**: state\_change 的 change 不显示 entity 前缀，例如 `agent.location → drawer1` → `location → drawer1`

***

## 现状分析

### EntityState

* **Extractor** ([state\_table.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/extractors/state_table.py#L83-L94))：每个 entry 已经携带 `step` 字段

* **Renderer** ([state\_table\_renderer.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/state_table_renderer.py))：

  * 第 135-154 行：按 key 分组，`bucket["steps"]` 和 `bucket["values"]` 是平行数组，但只有非空 new\_value 才 push 到 values

  * 第 163 行：`"value_text": " -> ".join(values)` — 无 step 信息

  * 第 184 行：`f"{row['label']}: {row['value_text']}"` — 最终的显示文本

**问题**：`steps` 和 `values` 是平行数组，且 values 跳过 None/空值，导致 step-value 对齐有隐患。需要改为存 `(step, value)` 对。

### ActionEffect

* **Renderer** ([action\_outcome\_renderer.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/action_outcome_renderer.py#L67-L76)) `_effect_text()`：

  ```python
  path = str(effect.get("path") or effect.get("key") or "-")
  return f"{path} -> {new_value}"
  ```

  直接使用完整的 `path`（如 `agent.location`、`cabinet 1.open`）

* **Extractor** ([action\_outcome.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/extractors/action_outcome.py#L101))：path 格式固定为 `{entity}.{attribute}`（entity 为 "global" 时无前缀）

**问题**：需要从 path 中剥离 entity 前缀，只留 attribute。

***

## 修改步骤

### 步骤 1: 修改 EntityState Renderer ([state\_table\_renderer.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/state_table_renderer.py))

**改动点 1**：第 135-154 行，把 `values` 和 `steps` 两个平行数组改为 `pairs` 列表

当前代码：

```python
grouped: Dict[str, Dict[str, Any]] = defaultdict(
    lambda: {"values": [], "steps": []}
)
max_step = 0

sorted_entries = sorted(
    entries,
    key=lambda entry: (str(entry.get("key", "?")), entry.get("step", 0)),
)

for entry in sorted_entries:
    key = str(entry.get("key", "?") or "?")
    step = int(entry.get("step", 0) or 0)
    new_value = entry.get("new_value")
    bucket = grouped[key]
    bucket["steps"].append(step)
    if new_value not in (None, ""):
        value_text = str(new_value)
        bucket["values"].append(value_text)
    max_step = max(max_step, step)

row_entries: List[Dict[str, Any]] = []
for key, bucket in sorted(grouped.items()):
    values = bucket["values"] or ["-"]
    row_entries.append(
        {
            "key": key,
            "label": key,
            "value_text": " -> ".join(values),
            "latest_step": max(bucket["steps"]) if bucket["steps"] else 0,
            "change_count": len(bucket["values"]),
        }
    )
```

改为：

```python
grouped: Dict[str, Dict[str, Any]] = defaultdict(
    lambda: {"pairs": [], "latest_step": 0}
)
max_step = 0

sorted_entries = sorted(
    entries,
    key=lambda entry: (str(entry.get("key", "?")), entry.get("step", 0)),
)

for entry in sorted_entries:
    key = str(entry.get("key", "?") or "?")
    step = int(entry.get("step", 0) or 0)
    new_value = entry.get("new_value")
    bucket = grouped[key]
    if new_value not in (None, ""):
        bucket["pairs"].append((step, str(new_value)))
    bucket["latest_step"] = max(bucket["latest_step"], step)
    max_step = max(max_step, step)

row_entries: List[Dict[str, Any]] = []
for key, bucket in sorted(grouped.items()):
    pairs = bucket["pairs"]
    if pairs:
        value_parts = [
            f"{val} (step{display_step_label(step)})"
            for step, val in pairs
        ]
        value_text = " -> ".join(value_parts)
    else:
        value_text = "-"
    row_entries.append(
        {
            "key": key,
            "label": key,
            "value_text": value_text,
            "latest_step": bucket["latest_step"],
            "change_count": len(pairs),
        }
    )
```

### 步骤 2: 修改 ActionEffect Renderer 的 `_effect_text()` ([action\_outcome\_renderer.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/action_outcome_renderer.py#L67-L76))

在 `_effect_text()` 中，将 `path` 去掉 entity 前缀（取 `.` 之后的部分）：

```python
@staticmethod
def _effect_text(effect: Dict[str, Any]) -> str:
    path = str(effect.get("path") or effect.get("key") or "-")
    if "." in path:
        path = path.split(".", 1)[1]
    new_value = effect.get("new_value")
    old_value = effect.get("old_value")
    if new_value not in (None, ""):
        return f"{path} -> {new_value}"
    if old_value not in (None, ""):
        return f"{path} was {old_value}"
    return path
```

**效果**：

| 原 path              | 新 path         |
| ------------------- | -------------- |
| `agent.location`    | `location`     |
| `cabinet 1.open`    | `open`         |
| `agent.held_object` | `held_object`  |
| `location`（无 dot）   | `location`（不变） |

### 步骤 3: 语法检查

对两个修改的文件进行 Python 语法检查。

***

## 修改文件清单

| 文件                                     | 改动类型      | 说明                                         |
| -------------------------------------- | --------- | ------------------------------------------ |
| `renderers/state_table_renderer.py`    | 修改 \~15 行 | 按步存 (step, value) 对，显示带 step 的 value chain |
| `renderers/action_outcome_renderer.py` | 修改 \~3 行  | `_effect_text` 中剥离 entity 前缀               |
| 其他文件                                   | 无改动       | extractor 无需改动                             |

