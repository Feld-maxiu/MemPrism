# Plan: 基于 Per-Key Delta 历史追踪的 EntityState 视图改造

## 目标

将 `outcome_type` 的判定逻辑从 **"delta\_s 是否为空 → no\_observed\_change"** 改为 **"每个 key 的 new\_value 与历史值做逐 key 比较"**。小模型（phi）全权负责提取 `action`、`entity`、`delta_s`（含 key + new\_value）。`outcome_type` 通过比较每个 key 的 new\_value 与历史记录来判定：只要有一个 key 的值变了 → `state_update`，全部没变 → `no_observed_change`。

Key 一致性问题通过 **prompt 驱动**解决：将当前已维护的所有 delta key 注入 prompt，要求模型在语义一致时复用已有 key，只有在全新概念时才创建新 key（且尽量一个词）。

***

## Step 1: 改造 `_validate_deltas()` — 返回 `(deltas, has_change)` + 保留所有 delta

**文件**: `agent_system/event_stream/event_stream.py`，第 351–371 行

### 当前行为

* 跳过 `state_memory[key] == new_value` 的 delta（直接丢弃）

* `new_value == "unknown"` 的也丢弃

* 只返回"真正变了"的 delta，其余丢弃

### 改造后

```python
def _validate_deltas(self, structured, raw, env_idx):
    if self._is_observation_action(structured, raw):
        return [], False
    validated = []
    has_change = False
    state_memory = self._state_memory[env_idx]
    for sd in getattr(structured, "delta_s", []) or []:
        key = str(getattr(sd, "key", "") or "").strip()
        if not key:
            continue
        if not self._delta_allowed_for_action(key, structured, raw):
            continue
        new_value = getattr(sd, "new_value", None)
        if str(new_value).strip().lower() == "unknown":
            continue
        # ★ 与历史值比较
        last_value = state_memory.get(key)
        if last_value is None or last_value != new_value:
            has_change = True
        # ★ 始终保留 delta
        validated.append(sd)
        state_memory[key] = new_value
    return validated, has_change
```

关键变化：

1. 不再跳过 `state_memory[key] == new_value` 的 delta——始终保留
2. 用 `last_value != new_value` 设置 `has_change` 标志（而非看 delta 列表是否为空）
3. 返回 `(validated_deltas, has_change)` 元组

***

## Step 2: 修改 `EventStream.append()` — 用 `has_change` 判定 outcome

**文件**: `agent_system/event_stream/event_stream.py`，第 255–262 行

### 当前代码

```python
if structured is not None:
    structured.delta_s = self._validate_deltas(structured, raw, env_idx)
    if structured.outcome_type != OutcomeType.EXCEPTION:
        structured.outcome_type = (
            OutcomeType.STATE_UPDATE
            if structured.delta_s          # ← 用 delta 是否为空判断
            else OutcomeType.NO_OBSERVED_CHANGE
        )
```

### 改造后

```python
if structured is not None:
    validated_deltas, has_change = self._validate_deltas(structured, raw, env_idx)
    structured.delta_s = validated_deltas
    if structured.outcome_type != OutcomeType.EXCEPTION:
        structured.outcome_type = (
            OutcomeType.STATE_UPDATE if has_change   # ← 用是否有变化判断
            else OutcomeType.NO_OBSERVED_CHANGE
        )
```

***

## Step 3: EventStream 新增 `get_key_set()` 并传给 annotator

**文件**: `agent_system/event_stream/event_stream.py`

### 3a. 新增 `get_key_set()` 方法

```python
def get_key_set(self, env_idx: int = 0) -> set:
    """返回当前已追踪的所有规范化 key，供 prompt 注入使用。"""
    return set(self._state_memory[env_idx].keys())
```

### 3b. 在 `store()` 中自动注入 key set 到 annotator

```python
def store(self, record, annotator=None, env_indices=None):
    keys = list(record.keys())
    if env_indices is None:
        env_indices = list(range(self._batch_size))

    for i, env_idx in enumerate(env_indices):
        # ★ 在标注前，把当前已维护的 key set 传给 annotator
        if annotator is not None and hasattr(annotator, 'set_delta_key_history'):
            annotator.set_delta_key_history(self.get_key_set(env_idx))

        raw = RawEvent(...)
        se = annotator(raw) if annotator else None
        self.append(raw, se, env_idx=env_idx)
```

***

## Step 4: annotator 新增 `set_delta_key_history()` 并改造 prompt

**文件**: `agent_system/event_stream/annotator.py`

### 4a. 新增 key history 存储和 setter

在 `EventAnnotator.__init__` 中新增：

```python
self._delta_key_history: set = set()
```

新增方法：

```python
def set_delta_key_history(self, keys: set) -> None:
    """注入当前已维护的 delta key 集合，供 prompt 构建使用。"""
    self._delta_key_history = set(keys)
```

### 4b. 改造 `_build_model_prompt()` — 注入 key set + 放松规则

当前 prompt 结构（约第 665–704 行）需要改以下三处：

**改动 1**：在 prompt 中注入已维护的 key 列表，要求模型复用。

在 `"Rules:"` 之前或之中插入：

```text
Existing delta keys (already tracked by the system):
{existing_keys}

Key reuse rule: When the semantic meaning of a state change matches an existing key above, you MUST use that exact key name. Only create a new key when the concept is genuinely new. New keys should be a single word or short phrase (e.g. "location", "held_object", "opened").
```

其中 `{existing_keys}` 由 `", ".join(sorted(self._delta_key_history))` 填充。如果集合为空，显示 `"(none yet — create appropriate keys)"`。

**改动 2**：放松规则 8（观察动作禁止 delta）。

当前（第 695 行）：

> Actions like look, examine, inspect are OBSERVATION actions and should NEVER produce delta\_s.

改为：

> Observation actions (look, examine, inspect) may produce delta\_s for factual state that is directly confirmed by the observation result. The system will determine whether it represents a real change by comparing against previously tracked values.

**改动 3**：放松规则 10（纯描述无变化禁止 delta）。

当前（第 697 行）：

> If the result only describes the currently visible state...delta\_s must be \[].

改为：删除此规则或改为：

> Provide delta\_s entries for any factual state you can extract. The system will compare against history to decide if a change actually occurred.

### 4c. 在 prompt Schema 中加入 key 命名建议

在 delta\_s 的 schema 说明中加入：

```text
"delta_s": [{"key": "reuse_existing_key_or_create_short_name", "new_value": "..."}]
```

***

## Step 5: 清除 annotator 中三处"以 delta 是否为空重判 outcome"的逻辑

**文件**: `agent_system/event_stream/annotator.py`

### 5a. `annotate()` 方法，第 275–277 行 — **直接删除**

### 5b. `_validate_model_output()` 方法，第 917–918 行 — 删除 `NO_OBSERVED_CHANGE` 强制覆盖

**改造前**:

```python
elif hard_outcome == OutcomeType.NO_OBSERVED_CHANGE and outcome != OutcomeType.EXCEPTION:
    outcome = hard_outcome
```

**改造后**: 删除这两行。只保留 EXCEPTION 强制覆盖。

### 5c. `_validate_model_output()` 方法，第 937–938 行 — **直接删除**

### 5d. `_merge()` 方法 — 无需改动

***

## Step 6: 验证 EntityStateExtractor 兼容

**文件**: `agent_system/view_compiler/extractors/state_table.py`

**预期无需改动**。Step 1-2 保证 delta\_s 始终保留，`no_observed_change` 事件也有 delta 参与 state table。EntityStateExtractor 的现有逻辑完全兼容。

***

## Step 7: 测试验证

1. 运行已有测试确保无回归：

```bash
cd /home/Administrator/memcompiler && conda run -n MemCompiler python -m pytest tests/ -x -q --tb=short 2>&1 | tail -40
```

1. 验证 prompt 注入逻辑：

```bash
cd /home/Administrator/memcompiler && conda run -n MemCompiler python -c "
from agent_system.event_stream.event_stream import EventStream
s = EventStream(batch_size=1)
s._state_memory[0] = {'location': 'desk 1', 'held_object': 'mug 1'}
assert s.get_key_set(0) == {'location', 'held_object'}
print('get_key_set OK')
"
```

1. 通过 ALFWorld 评估并抽查 `step_*.png`，确认：

   * 模型 prompt 中包含已追踪 key

   * `look` 能展示 delta

   * `go to X` 的 key 与上次一致，第二次去同一位置显示 `no_observed_change`

   * EntityState 视图展示所有追踪的 key-value 对

***

## 涉及文件总览

| 文件                | 改动                                                                     | 影响                      |
| ----------------- | ---------------------------------------------------------------------- | ----------------------- |
| `event_stream.py` | 重构 `_validate_deltas()` 返回 `(deltas, has_change)`，保留所有 delta           | 核心逻辑                    |
| `event_stream.py` | 改 `append()` 用 `has_change` 判 outcome                                  | 核心逻辑                    |
| `event_stream.py` | 新增 `get_key_set()` 方法                                                  | prompt 注入用              |
| `event_stream.py` | 改 `store()` 在标注前自动注入 key set 到 annotator                               | 数据流打通                   |
| `annotator.py`    | `__init__` 新增 `_delta_key_history`，新增 `set_delta_key_history()`        | 接收 key set              |
| `annotator.py`    | 改造 `_build_model_prompt()` 注入 key set + 放松规则 8/10                      | **核心**：prompt 驱动 key 一致 |
| `annotator.py`    | 删除 `annotate()` 中 delta 驱动的 outcome 覆盖（第 275–277 行）                    | 移除过早判定                  |
| `annotator.py`    | 删除 `_validate_model_output()` 中 `NO_OBSERVED_CHANGE` 强制覆盖（第 917–918 行） | 不再让规则压制模型               |
| `annotator.py`    | 删除 `_validate_model_output()` 中 delta 驱动的 outcome 覆盖（第 937–938 行）      | 移除冗余重判                  |
| `state_table.py`  | 无需改动                                                                   | —                       |
| `base.py`         | 无需改动                                                                   | —                       |
| `compiler.py`     | 无需改动                                                                   | —                       |

***

## 数据流总览（改造后）

```
EventStream._state_memory = {"location": "desk 1", "held_object": "mug 1"}
        │
        ▼
EventStream.store()  ──→  annotator.set_delta_key_history({"location", "held_object"})
        │                        │
        │                        ▼
        │               _build_model_prompt()
        │               "Existing delta keys: location, held_object
        │                Reuse them if semantically same..."
        │                        │
        │                        ▼
        │               小模型输出 delta_s
        │               {"key": "location", "new_value": "microwave 1"}  ← 复用了已有 key
        │                        │
        ▼                        ▼
EventStream._validate_deltas()
  state_memory.get("location") → "desk 1"
  "microwave 1" != "desk 1" → has_change = True
  state_memory["location"] = "microwave 1"
  delta_s 保留（key="location"）
        │
        ▼
EventStream.append()
  outcome_type = STATE_UPDATE  ← 基于 has_change
        │
        ▼
EntityStateExtractor
  状态表: location: desk 1 → microwave 1
```

