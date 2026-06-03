# Plan: EntityState 视图保留重复 new_value，不再压缩连续相同值

## 目标

当前 EntityState 图中，即使 extractor 已经保留了所有 step 的 `new_value`，renderer 仍然会把连续相同值压缩掉，例如：

```text
location: middle of a room
seen_objects: cabinet 8, ... -> nothing
```

而不会显示：

```text
location: middle of a room -> middle of a room -> middle of a room -> middle of a room
seen_objects: cabinet 8, ... -> nothing -> nothing -> nothing
```

这会让模型看不到“自己重复做了没用动作”的轨迹。因此要修改 renderer：**所有 new_value 都要显示，哪怕和上一次完全相同。**

---

## 根因定位

### extractor 没有丢值
在 [state_table.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/extractors/state_table.py) 中：

```python
for sd in delta_s:
    ...
    state_changes[key].append({
        "time": time_val,
        "step": step,
        "new": new_val,
    })
```

extractor 已经把每一步的相同值都完整保留下来了，没有去重。

### renderer 在压缩连续重复值
在 [state_table_renderer.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/state_table_renderer.py) 中：

```python
if not bucket["values"] or bucket["values"][-1] != value_text:
    bucket["values"].append(value_text)
```

这段逻辑会把连续相同值压成一个，从而丢失“重复无效动作”的证据。

---

## Step 1: 修改 renderer，保留所有 new_value

**文件**: `agent_system/view_compiler/renderers/state_table_renderer.py`

### 当前代码

```python
for entry in sorted_entries:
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

### 改造后

```python
for entry in sorted_entries:
    key = str(entry.get("key", "?") or "?")
    step = int(entry.get("step", 0) or 0)
    new_value = entry.get("new_value")
    bucket = grouped[key]
    bucket["steps"].append(step)
    if new_value not in (None, ""):
        value_text = str(new_value)
        bucket["values"].append(value_text)   # 不再去重
    max_step = max(max_step, step)
```

**唯一改动**：删除连续重复值的去重判断。

---

## Step 2: 保持其余逻辑不变

以下逻辑全部保持不变：

- extractor 仍然按 key 收集所有 delta
- renderer 仍然按 key 分组
- `value_text` 仍然使用：
  ```python
  " -> ".join(values)
  ```
- `change_count` 仍然使用：
  ```python
  len(bucket["values"])
  ```

这样改完后，`change_count` 会准确反映**记录次数**，而不是“去重后的不同值数目”。这正符合你的需求——模型能看到“自己做了很多次但没用”。

---

## Step 3: 验证

运行一个最小验证脚本：

```bash
cd /home/Administrator/memcompiler && conda run -n MemCompiler python -c "
from agent_system.view_compiler.extractors.state_table import EntityStateExtractor
from agent_system.view_compiler.renderers.state_table_renderer import EntityStateRenderer
from agent_system.view_compiler.view_types import Granularity

e = EntityStateExtractor()
events = [
    {'delta_s': [{'key': 'location', 'new_value': 'middle of a room'}], 'time': 1.0},
    {'delta_s': [{'key': 'location', 'new_value': 'middle of a room'}], 'time': 2.0},
    {'delta_s': [{'key': 'location', 'new_value': 'middle of a room'}], 'time': 3.0},
    {'delta_s': [{'key': 'location', 'new_value': 'middle of a room'}], 'time': 4.0},
]
result = e.extract(events, Granularity.FINE)
r = EntityStateRenderer()
img = r.render(result)
for entry in result.entries:
    print(f\"{entry['key']}: {entry['new_value']}\")
print('entries:', len(result.entries))
print('row_count:', img.info.get('entity_state_row_count'))
"
```

### 预期结果

- extractor 仍然输出 4 条 entry
- renderer 分组后只有 1 行 row
- 该行显示为：
  ```text
  location: middle of a room -> middle of a room -> middle of a room -> middle of a room
  ```

---

## 影响范围

**只改 1 个文件**：

| 文件 | 改动 |
|------|------|
| `state_table_renderer.py` | 删除重复值去重逻辑 |

不改 extractor，不改 prompt，不改 event_stream。
