# Plan: EntityState 视图简化 — 只显示 key，不做 entity/attribute 拆分

## 目标

去掉 `_resolve_state_slot` 的复杂解析逻辑。EntityState 视图中每个条目直接显示原始 delta key 和对应值，格式为：

```
key: value
```

例如：

* `location: desk 1 → microwave 1`

* `drawer 1: closed → open → closed`

不再做 `entity.attribute` 拆分，不再有 `agent.drawer 1` 这种错误显示。

***

## Step 1: 简化 EntityStateExtractor — 去掉 `_resolve_state_slot` 和 `_GLOBAL_SLOT_ALIASES`

**文件**: `agent_system/view_compiler/extractors/state_table.py`

### 1a. 删除 `_GLOBAL_SLOT_ALIASES` 和 `_resolve_state_slot()`

删除第 36-73 行（类变量 `_GLOBAL_SLOT_ALIASES` 和类方法 `_resolve_state_slot`）。

### 1b. 简化 `extract()` 中的 delta 收集逻辑

**当前** (第 93-110 行):

```python
for i, ev in enumerate(events):
    ...
    for sd in delta_s:
        key = self._safe_get(sd, "key", "")
        new_val = self._safe_get(sd, "new_value", None)
        if not key:
            continue
        obj, attr = self._resolve_state_slot(key, str(entity))
        state_changes[obj][attr].append({...})
```

**改为**:

```python
for i, ev in enumerate(events):
    ...
    for sd in delta_s:
        raw_key = str(self._safe_get(sd, "key", "")).strip()
        new_val = self._safe_get(sd, "new_value", None)
        if not raw_key:
            continue
        key = raw_key.lower()
        state_changes[key].append({
            "time": time_val,
            "step": step,
            "new": new_val,
        })
```

`state_changes` 类型从 `Dict[str, Dict[str, List[Dict]]]` 变为 `Dict[str, List[Dict]]`。

### 1c. 简化 entries 构建

**当前** (第 128-154 行): 按 obj\_name, attr\_name 两层遍历。

**改为**: 按 key 单层遍历，每个 entry 只用 `key` 和 `new_value` 两个字段。

```python
for key_name, changes in sorted(state_changes.items()):
    ...
    for ch in sampled:
        entries.append({
            "key": key_name,
            "new_value": ch["new"],
            "step": ch["step"],
            "time": ch["time"],
        })
```

### 1d. 简化 summary/labels

**当前**:

```python
labels = [f"{n} objects", f"{m} attributes"]
summary = {"object_count": ..., "attribute_count": ..., ...}
```

**改为**:

```python
labels = [f"{len(state_changes)} keys"]
summary = {"key_count": len(state_changes), "change_count": len(entries), ...}
```

***

## Step 2: 简化 EntityStateRenderer — 去掉 entity 分组和排序

**文件**: `agent_system/view_compiler/renderers/state_table_renderer.py`

### 2a. 去掉 `grouped[(obj, attr)]` 分组

**当前** (第 138-163 行): 用 `(obj, attr)` tuple 做分组，计算 value 变化链。

**改为**: 用 `key` 字符串做分组。

```python
grouped: Dict[str, Dict[str, Any]] = defaultdict(
    lambda: {"values": [], "steps": []}
)

for entry in entries:
    key = str(entry.get("key", "?") or "?")
    step = int(entry.get("step", 0) or 0)
    new_value = entry.get("new_value")
    bucket = grouped[key]
    bucket["steps"].append(step)
    if new_value not in (None, ""):
        value_text = str(new_value)
        if not bucket["values"] or bucket["values"][-1] != value_text:
            bucket["values"].append(value_text)
    max_step = max(max_step, step)
```

### 2b. 去掉 `entity_scores` / `primary_entity` 排序

删除第 180-208 行的复杂排序逻辑。

**改为**: 按 key 名字母顺序排序即可。

```python
def _row_sort_key(item: Dict[str, Any]) -> str:
    return item["label"]

row_entries.sort(key=_row_sort_key)
```

### 2c. 简化 row\_entries 构建

**当前** (第 165-178 行):

```python
for (obj, attr), bucket in grouped.items():
    label = f"{obj}.{attr}" if obj and obj != "global" else attr
```

**改为**:

```python
for key, bucket in grouped.items():
    values = bucket["values"] or ["-"]
    row_entries.append({
        "key": key,
        "label": key,
        "value_text": " -> ".join(values),
        "latest_step": max(bucket["steps"]) if bucket["steps"] else 0,
        "change_count": len(bucket["values"]),
    })
```

***

## Step 3: 验证

运行验证脚本确认改动正确：

```bash
cd /home/Administrator/memcompiler && conda run -n MemCompiler python -c "
from agent_system.view_compiler.extractors.state_table import EntityStateExtractor
from agent_system.view_compiler.view_types import Granularity

e = EntityStateExtractor()
events = [
    {'delta_s': [{'key': 'location', 'new_value': 'desk 1'}], 'entity': 'agent', 'time': 1.0},
    {'delta_s': [{'key': 'location', 'new_value': 'microwave 1'}, {'key': 'drawer 1', 'new_value': 'closed'}], 'entity': 'agent', 'time': 2.0},
    {'delta_s': [{'key': 'drawer 1', 'new_value': 'open'}], 'entity': 'agent', 'time': 3.0},
]
result = e.extract(events, Granularity.FINE)
for entry in result.entries:
    print(f\"{entry['key']}: {entry['new_value']}\")
print(f'labels: {result.labels}')
"
```

预期输出：

```
location: desk 1
location: microwave 1
drawer 1: closed
drawer 1: open
labels: ['2 keys']
```

***

## 涉及文件

| 文件                        | 改动                                                                 |
| ------------------------- | ------------------------------------------------------------------ |
| `state_table.py`          | 删除 `_GLOBAL_SLOT_ALIASES` + `_resolve_state_slot()`，简化 `extract()` |
| `state_table_renderer.py` | 去掉 `(obj,attr)` 分组和 entity 排序，直接用 key 分组和排序                        |

