# Plan: TemporalTrace & ActionEffect 视图的 Outcome Type 显示逻辑修改

## 需求

对 TemporalTrace 和 ActionEffect 两个视图统一 outcome type 的判定逻辑：

1. **delta\_s 为空** → 显示为 `no_observed_change`
2. **维护全量 key→new\_value 历史表**：若事件的所有 delta key 的 new\_value 都与该 key 上次记录的 new\_value 相同 → 显示为 `no_observed_change`
3. **任一 key 的 new\_value 与上次不同** → 显示为 `state_change`，changes 只显示**变化的** key（不显示未变化的 key）

## 现状分析

### TemporalTrace

* **Extractor** ([timeline.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/extractors/timeline.py#L52-L83)):

  * 已有 `last_new_value_by_key` 维护跨事件的全量历史

  * 已在 `delta_keys` 中跳过重复值（line 82-83 `if prev_value == new_value: continue`）

  * **缺少**：没有基于 delta 分析覆写 `outcome_type` 字段

* **Renderer** ([timeline\_renderer.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/timeline_renderer.py#L73-L81)):

  * 直接读取 `entry.get("outcome_type", "-")`，extractor 给什么就显示什么

  * `outcome_label()` 已支持 `"no_observed_change"` 和 `"state_update"` 标签

### ActionEffect

* **Extractor** ([action\_outcome.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/extractors/action_outcome.py#L123-L211)):

  * 已有 `last_observed_values` 维护跨事件的全量历史

  * 已有 `repeated_observation` 检测（line 172-177）和 `display_outcome` 覆写（line 178）

  * 已有 `observed_change` 标记 per effect（line 149-154）

  * **缺少**：delta\_s 为空时未显式设置 `display_outcome = "no_observed_change"`

* **Renderer** ([action\_outcome\_renderer.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/action_outcome_renderer.py)):

  * `_attempt_text()` 已根据 `display_outcome` 分别显示 `no_observed_change` / `state_change: ...`（line 131-141）

  * `_attempt_text()` 已通过 `observed_change` 过滤只显示变化的 effects（line 120）

  * **渲染层无需改动**

## 详细修改步骤

### 步骤 1: 修改 TemporalTrace Extractor ([timeline.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/extractors/timeline.py))

**位置**: 在 `records.append(rec)` 之前（当前 line 90），在 delta\_s 遍历之后

**逻辑**:

```
遍历完 delta_s 后：
  if delta_s 为空:
      rec["outcome_type"] = "no_observed_change"
  elif rec["delta_keys"] 为空 (表示所有 key 都与上次相同):
      rec["outcome_type"] = "no_observed_change"
  else:
      rec["outcome_type"] = "state_update"
```

**注意**: 保留 exception 优先级——如果原始 outcome 是 exception，不覆盖。需要在 delta 分析后判断。

具体实现为在 line 69（`delta_s = self._safe_get(ev, "delta_s", [])`）之后、line 90（`records.append(rec)`）之前加入逻辑。

**伪代码**:

```python
delta_s = self._safe_get(ev, "delta_s", [])
if not delta_s:
    rec["outcome_type"] = "no_observed_change"
else:
    # ... existing delta processing ...
    # After all delta processing:
    if not rec["delta_keys"]:  # all keys unchanged
        rec["outcome_type"] = "no_observed_change"
    else:
        rec["outcome_type"] = "state_update"
records.append(rec)
```

当前代码结构：

```python
delta_s = self._safe_get(ev, "delta_s", [])       # line 70
if delta_s:                                        # line 71
    for sd in delta_s:                             # line 72
        ...                                        # line 73-89
records.append(rec)                                # line 90
```

需要改为：

```python
delta_s = self._safe_get(ev, "delta_s", [])
if not delta_s:
    rec["outcome_type"] = "no_observed_change"
else:
    for sd in delta_s:
        ...  # existing processing
    if not rec["delta_keys"]:
        rec["outcome_type"] = "no_observed_change"
    else:
        rec["outcome_type"] = "state_update"
records.append(rec)
```

### 步骤 2: 修改 ActionEffect Extractor ([action\_outcome.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/extractors/action_outcome.py))

**位置**: line 134-178，在 `delta_s = self._safe_get(ev, "delta_s", []) or []` 之后

**当前逻辑**（line 134）:

```python
delta_s = self._safe_get(ev, "delta_s", []) or []
```

之后的 `for sd in delta_s:` 会在 delta\_s 为空时直接跳过（不执行循环体），导致：

* `effects = []`

* `consequence_parts = []`

* `comparable_effect_count = 0`

* `observed_change_count = 0`

* `repeated_observation = False` (因为 `bool(effects)` 为 False)

**改动**: 在 delta\_s 遍历前加入空 delta 检测：

```python
delta_s = self._safe_get(ev, "delta_s", []) or []
if not delta_s:
    outcome = "no_observed_change"
    display_outcome = "no_observed_change"
else:
    # ... existing delta processing ...
```

具体来说，需要把 line 134-178 的现有逻辑包裹在 `if delta_s:` 中，然后加入 `else` 分支。

当前代码结构（lines 134-178）:

```python
delta_s = self._safe_get(ev, "delta_s", []) or []

consequence_parts: List[str] = []
effects: List[Dict[str, Any]] = []
comparable_effect_count = 0
observed_change_count = 0
for sd in delta_s:              # <-- 空 delta 直接跳过
    ...                          # lines 141-169
consequence = ...                # line 170
repeated_observation = ...       # lines 172-177
display_outcome = ...            # line 178
```

需要改为：

```python
delta_s = self._safe_get(ev, "delta_s", []) or []

consequence_parts: List[str] = []
effects: List[Dict[str, Any]] = []
comparable_effect_count = 0
observed_change_count = 0

if delta_s:
    for sd in delta_s:
        ...  # existing processing (lines 141-169)
    consequence = "; ".join(consequence_parts) if consequence_parts else outcome
    repeated_observation = (
        bool(effects)
        and comparable_effect_count > 0
        and observed_change_count == 0
        and "exception" not in outcome
    )
    display_outcome = "no_observed_change" if repeated_observation else outcome
else:
    consequence = outcome
    repeated_observation = False
    display_outcome = "no_observed_change"
```

**注意**: 当 delta\_s 不为空但 `repeated_observation=True` 时，`display_outcome` 已经被设为 `"no_observed_change"`（现有逻辑 line 178）。这是满足需求 2 的。

### 步骤 3: 验证 TemporalTrace Renderer 不变

* [timeline\_renderer.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/timeline_renderer.py#L73-L80): 读取 `entry.get("outcome_type", ...)` 和 `entry.get("delta_keys", [])`，extractor 覆写后自动生效。

* `outcome_label()` 已识别 `"state_update"` 和 `"no_observed_change"`。

* `outcome_color()` 已为 `"state_update"/"state_change"` 返回蓝色 COLOR\_STATE\_CHANGE。

### 步骤 4: 验证 ActionEffect Renderer 不变

* [action\_outcome\_renderer.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/action_outcome_renderer.py#L120): 已按 `observed_change` 过滤 effects

* [line 131-141](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/action_outcome_renderer.py#L131-L141): 已根据 outcome 分别显示 `exception` / `no_observed_change` / `state_change: ...`

* 无需改动

### 步骤 5: 语法检查

修改完成后对 `timeline.py` 和 `action_outcome.py` 分别进行 Python 语法检查。

## 修改文件清单

| 文件                                     | 改动类型      | 说明                                      |
| -------------------------------------- | --------- | --------------------------------------- |
| `extractors/timeline.py`               | 修改 \~10 行 | 加 delta-based outcome 覆写逻辑              |
| `extractors/action_outcome.py`         | 修改 \~10 行 | 加空 delta 分支，设 display\_outcome          |
| `renderers/timeline_renderer.py`       | 无改动       | 已有逻辑兼容                                  |
| `renderers/action_outcome_renderer.py` | 无改动       | 已有逻辑兼容                                  |
| `renderers/base.py`                    | 无改动       | `outcome_label`/`outcome_color` 已支持所需标签 |

