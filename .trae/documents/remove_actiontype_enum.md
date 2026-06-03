# Plan: 去除 ActionType 枚举类 + 同步 Retry Prompt

## 需求

1. 去除 `ActionType` Flag 枚举类，action type 改为纯字符串
2. Retry prompt 的允许值列表与主 prompt 的 schema 保持一致（不修改主 prompt）

***

## 现状分析

`ActionType` 是 `Flag` 枚举，支持位运算组合。分布在 12 个文件中，2 个文件为 unused import。核心使用模式：

| 模式                              | 位置                                                   | <br />                                                       |
| ------------------------------- | ---------------------------------------------------- | :----------------------------------------------------------- |
| 位运算 AND/OR (`act_type & X`, \`X | Y\`)                                                 | `events.py`, `annotator.py`, `encoder.py`, `event_stream.py` |
| 等值比较 (`== ActionType.X`)        | `annotator.py`, `test_event_stream_scenario.py`      | <br />                                                       |
| 枚举迭代 (`for m in ActionType`)    | `events.py`, `annotator.py`                          | <br />                                                       |
| isinstance 检查                   | `annotator.py`                                       | <br />                                                       |
| 类型标注                            | `encoder.py`, `annotator.py`, `event_stream.py`      | <br />                                                       |
| Unused import                   | `offline_labeler.py`, `test_compiler_on_alfworld.py` | <br />                                                       |

***

## 修改步骤

### 步骤 1: `events.py` — 删除 ActionType，改 StructuredEvent.act\_type 为 str

**位置**: [events.py L36-L46](file:///home/Administrator/memcompiler/agent_system/event_stream/events.py#L36-L46)

**改动**:

* 删除 `class ActionType(Flag)` 整个类

* 删除 `from enum import Flag`（如果 Flag 没有其它用途）

* `StructuredEvent.act_type` 类型从 `ActionType` 改为 `str`，默认值 `""`

* `refresh_tags()` 中：

  * 删除 `for m in ActionType: if m and self.act_type & m: tags.add(...)` → 改为 `if self.act_type: tags.add(f"act:{self.act_type}")`

  * 删除 `if self.act_type & (ActionType.FIX | ActionType.MODIFY): tags.add("state_mutation")` → 改为 `if self.act_type in ("fix", "modify"): tags.add("state_mutation")`

### 步骤 2: `event_stream.py` — 改 ScopeFilter.act\_types 为 Set\[str]

**位置**: [event\_stream.py](file:///home/Administrator/memcompiler/agent_system/event_stream/event_stream.py)

**改动**:

* 删除 `from .events import ActionType`（如果只引入了 ActionType）

* `ScopeFilter.__init__`: `act_types: Optional[Set[ActionType]]` → `act_types: Optional[Set[str]]`

* 删除 `_combine_flags()` 静态方法

* `self.act_types = self._combine_flags(act_types)` → `self.act_types = set(act_types) if act_types else set()`

* `_accept()` L140: `se.act_type & self.act_types` → `se.act_type in self.act_types`

### 步骤 3: `annotator.py` — 改所有 ActionType 引用为 str

**文件**: [annotator.py](file:///home/Administrator/memcompiler/agent_system/event_stream/annotator.py)

#### 3a: `_ACTION_RULES`

所有 `ActionType.X` 枚举值 → 对应字符串：

```python
(NOOP, "noop")
(NAVIGATE, "navigate")
(RETRIEVE, "retrieve")
(SUBMIT, "submit")
(MODIFY, "modify")
(FIX, "fix")
(INPUT, "input")
(CLICK, "click")
(TERMINATE, "terminate")
```

#### 3b: `_classify_action()` 返回类型

`-> ActionType` → `-> str`，返回 `ActionType.OTHER` → `"other"`，返回 `ActionType.NOOP` → `"noop"`，返回 `ActionType.TERMINATE` → `"terminate"`

#### 3c: `_generate_tags()` 参数类型

`act_type: ActionType` → `act_type: str`
`act_type & (ActionType.FIX | ActionType.MODIFY)` → `act_type in ("fix", "modify")`

#### 3d: `_parse_action_type()`

整个方法简化：直接返回字符串，不再做 enum 映射。保留 alias 逻辑但输出字符串：

```python
def _parse_action_type(raw_value: Any) -> str:
    if raw_value is None:
        return "other"
    if isinstance(raw_value, str):
        return raw_value.strip().lower() or "other"
    if isinstance(raw_value, list):
        return str(raw_value[0]).strip().lower() if raw_value else "other"
    return str(raw_value).strip().lower() or "other"
```

#### 3e: `_validate_model_output()`

`act_type != ActionType.OTHER` → `act_type != "other"`（L907, L910）

#### 3f: `_merge()`

`rule_se.act_type != ActionType.OTHER` → `rule_se.act_type != "other"`（L991）

### 步骤 4: `encoder.py` — 改位运算为字符串比较

**文件**: [encoder.py](file:///home/Administrator/memcompiler/agent_system/view_planner/encoder.py)

#### `_primary_action_index()`

* 参数类型 `Optional[ActionType]` → `Optional[str]`

* `order` 列表从 `[ActionType.CLICK, ...]` → `["click", "input", "modify", "submit", "retrieve", "fix", "navigate", "other"]`

* `act_type & action_flag` → `act_type == action_flag`

#### 位运算计数（L250-264）

* `act & ActionType.CLICK` → `act == "click"`，以此类推

### 步骤 5: 测试文件 — 批量替换

涉及 5 个测试文件，全部将 `ActionType.X` → `"x"` 字符串，删除 `ActionType` import：

| 文件                                | 改动                                                                                                   |
| --------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `test_view_compiler.py`           | `ActionType.MODIFY` → `"modify"`，`ActionType.RETRIEVE` → `"retrieve"`，`ActionType.CLICK` → `"click"` |
| `test_memcompiler_v3_contract.py` | 同上模式                                                                                                 |
| `test_recent_trace_rendering.py`  | `ActionType.MODIFY` → `"modify"`                                                                     |
| `test_event_stream_scenario.py`   | `== ActionType.NAVIGATE` → `== "navigate"`，`== ActionType.INPUT` → `== "input"`                      |
| `test_view_planner.py`            | `ActionType.CLICK` / `ActionType.INPUT` → 对应字符串                                                      |

### 步骤 6: 清理 unused import

| 文件                             | 改动                                         |
| ------------------------------ | ------------------------------------------ |
| `offline_labeler.py`           | 删除 `ActionType` from import                |
| `test_compiler_on_alfworld.py` | 删除 `ActionType` from import                |
| `event_stream.py`              | 检查是否只用 ActionType，若是则删除 import             |
| `__init__.py`                  | 删除 `ActionType` from import 和 `__all__` 条目 |

### 步骤 7: Retry prompt 同步

**位置**: [annotator.py L779](file:///home/Administrator/memcompiler/agent_system/event_stream/annotator.py#L779)

当前主 prompt 的 schema 是 `"act_type": "put|go|open|look|examine|other"`，retry prompt 写的是 `click, input, modify, submit, retrieve, fix, navigate, noop, terminate, other`。

改为与主 prompt 一致：

```python
"Allowed act_type values: put, go, open, look, examine, other.\n"
```

### 步骤 8: 语法检查

对所有修改的文件逐个进行 Python 语法检查。

***

## 修改文件清单

| 文件                                         | 改动量    | 说明                                  |
| ------------------------------------------ | ------ | ----------------------------------- |
| `event_stream/events.py`                   | \~20 行 | 删除 ActionType，改 StructuredEvent     |
| `event_stream/event_stream.py`             | \~10 行 | 改 ScopeFilter 为 Set\[str]           |
| `event_stream/annotator.py`                | \~50 行 | 全面替换 ActionType→str，同步 retry prompt |
| `event_stream/__init__.py`                 | \~3 行  | 删除 ActionType re-export             |
| `view_planner/encoder.py`                  | \~20 行 | 位运算→字符串比较                           |
| `view_planner/training/offline_labeler.py` | \~1 行  | 删除 unused import                    |
| `tests/test_view_compiler.py`              | \~8 行  | 枚举→字符串                              |
| `tests/test_memcompiler_v3_contract.py`    | \~8 行  | 枚举→字符串                              |
| `tests/test_recent_trace_rendering.py`     | \~2 行  | 枚举→字符串                              |
| `tests/test_event_stream_scenario.py`      | \~6 行  | 枚举→字符串                              |
| `tests/test_view_planner.py`               | \~3 行  | 枚举→字符串                              |
| `scripts/test_compiler_on_alfworld.py`     | \~1 行  | 删除 unused import                    |

