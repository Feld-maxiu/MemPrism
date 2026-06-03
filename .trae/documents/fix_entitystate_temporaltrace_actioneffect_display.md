# Plan: 去掉 EntityState 顶部 strip；修正 no\_observed\_change / state\_update 一致性；精简并重写完整提取示例

## 目标

按你最新反馈，处理 3 个问题：

1. **EntityState 顶部不要再有 TemporalTrace 风格条带**
2. **修正** **`state_update`** **/** **`no_observed_change`** **的一致性**：如果某个 key 的 `new_value` 与上次一致，那么结构化事件本体的 outcome 就不该还是 `state_update`
3. **不额外新增复杂的 go to 专项规则**，而是通过**精简且完整的 few-shot examples** 去稳定 entity / act\_type / delta\_s 的提取，尤其让模型学会导航动作的 entity 应该怎么抽

***

## 对你最新反馈的理解

你说得很对：

> 现在 prompt 里已经有 `go to` 的例子了，问题不一定要靠再补一条复杂规则解决。可以减少例子数量，但把例子写完整（包含 `act_type`、`entity`、`delta_s` 等）。

这意味着：

* 问题 3 更适合通过 **examples 质量** 来修，而不是靠单独增加一段导航专用规则

* 目标是：**例子更少，但每个例子更完整、更统一**

我会按这个思路改。

***

## 改动 1：去掉 EntityState 顶部 strip

### 根因

当前是 `compiler.py` 主动给 `ENTITY_STATE` 注入 recent events：

* [compiler.py:247-283](file:///home/Administrator/memcompiler/agent_system/view_compiler/compiler.py#L247-L283)

然后 `state_table_renderer.py` 画出来：

* [state\_table\_renderer.py:204-211](file:///home/Administrator/memcompiler/agent_system/view_compiler/renderers/state_table_renderer.py#L204-L211)

### 实现方案

**文件**: `agent_system/view_compiler/compiler.py`

修改 `_attach_unfiltered_recent_events()`：

* 对 `ENTITY_STATE` 直接返回 `data`

* 不再附加 `_recent_events`

### 结果

* EntityState 上方不会再有 TemporalTrace 样式条带

* 图中只保留 state rows

***

## 改动 2：修正 `state_update` / `no_observed_change` 的一致性

### 你的核心质疑

你指出：

> 如果 `no_observed_change` 的定义就是“这次 `new_value` 和上次一致”，那为什么现在还有 `state_update`？

这是对的，说明现在出现了：

* 底层 structured outcome 还是 `state_update`

* 但 TemporalTrace 因显示层去掉重复值，表现成 `changes: -`

这在语义上不一致。

### 正确目标

底层逻辑应该满足：

* `delta_s` 仍然保留全部值（这样 EntityState 才能显示全部）

* 但 `outcome_type` 必须只看“相对上一次是否真的变化”

也就是：

```python
structured.delta_s = all validated deltas
structured.outcome_type = STATE_UPDATE if any key changed else NO_OBSERVED_CHANGE
```

### 实现方案

**文件**: `agent_system/event_stream/event_stream.py`

重点检查并必要时修正：

* `_validate_deltas()` 是否已经返回 `validated_deltas + has_change`

* `append()` 是否使用 `has_change`，而不是 `len(delta_s)`，来决定 `state_update/no_observed_change`

### 如果当前实现已经如此，但问题仍出现

那就说明还有两种可能：

1. 同一语义用了不同 key，例如：

   * `location`

   * `current_location`
2. 同一语义的 `new_value` 字符串不完全一致，例如：

   * `countertop 1`

   * `countertop 1 `&#x20;

   * `Countertop 1`

因此在检查时要一起核对：

* key 规范是否统一

* value 规范是否统一

### 结果

修完后，TemporalTrace 里不应再出现：

```text
outcome: state_update | changes: -
```

而应该变成：

```text
outcome: no_observed_change | changes: -
```

同时 EntityState 仍然保留重复 `new_value`。

***

## 改动 3：精简并重写 annotator prompt 的完整提取示例

### 当前问题

你贴出来的 examples 现在长这样：

```text
- action='go to desk 1', result='You arrive at desk 1.' -> delta_s=[{"key":"location","new_value":"desk 1"}]
- action='open cabinet 1', result='cabinet 1 is open' -> delta_s=[{"key":"cabinet 1","new_value":"open"}]
- action='go to drawer 1', result='You arrive at drawer 1. The drawer 1 is closed.' -> delta_s=[{"key":"location","new_value":"drawer 1"},{"key":"drawer 1","new_value":"closed"}]
...
```

这些例子的问题是：

* 只有 `delta_s`

* 没显式写 `entity`

* 没显式写 `act_type`

* 模型只能从上下文猜 entity 应该是什么

所以即使有 `go to drawer 1` 的例子，也未必足够稳定地学会：

```text
entity = drawer 1
act_type = navigate
```

### 你的要求

你希望：

* 例子减少一点

* 但每个例子给完整结构

* 包含：

  * `act_type`

  * `entity`

  * `delta_s`

### 实现方案

**文件**: `agent_system/event_stream/annotator.py`

不额外新增复杂 go to 专项规则，只重写 prompt examples，把它们改成完整的 few-shot 示例。

### 建议保留 4 个核心例子

#### 例子 1：导航

```text
- action='go to drawer 1', result='You arrive at drawer 1. The drawer 1 is closed.'
  -> {"entity":"drawer 1","act_type":"go","delta_s":[{"key":"location","new_value":"drawer 1"},{"key":"drawer 1","new_value":"closed"}]}
```

#### 例子 2：打开容器

```text
- action='open cabinet 1', result='You open the cabinet 1. The cabinet 1 is open.'
  -> {"entity":"cabinet 1","act_type":"open","delta_s":[{"key":"cabinet 1","new_value":"open"}]}
```

#### 例子 3：放置物体

```text
- action='put mug in cabinet 1', result='You put the mug in cabinet 1.'
  -> {"entity":"mug","act_type":"put","delta_s":[{"key":"held_object","new_value":"(none)"},{"key":"mug","new_value":"inside cabinet 1"}]}
```

#### 例子 4：观察

```text
- action='look at drawer 1', result='drawer 1 is closed'
  -> {"entity":"drawer 1","act_type":"retrieve","delta_s":[{"key":"drawer 1","new_value":"closed"}]}
```

#### 例子 5：NoOp

```text
- action='NoOp', result='done'
  -> {"entity":"unknown","act_type":"noop","delta_s":[]}
```

### 这样改的好处

* 不需要再额外写一大段导航规则

* 但模型能从完整示例里直接学到：

  * `go to drawer 1` 时，`entity = drawer 1`

  * `act_type = navigate`

  * location 变化和目标对象状态可以同时抽

这比现在只给 `delta_s` 的短例子更稳定。

***

## 涉及文件

| 文件                                          | 改动                                                     |
| ------------------------------------------- | ------------------------------------------------------ |
| `agent_system/view_compiler/compiler.py`    | 不再给 EntityState 注入 recent strip                        |
| `agent_system/event_stream/event_stream.py` | 核查并修正底层 `state_update/no_observed_change` 判定一致性        |
| `agent_system/event_stream/annotator.py`    | 精简并重写完整 few-shot examples（含 act\_type、entity、delta\_s） |

***

## 验证

### 验证 1：EntityState 顶部 strip 消失

确认：

* `ENTITY_STATE` view 的 `summary` 不再包含 `_recent_events`

* 渲染图顶部不再有 TemporalTrace 风格条带

### 验证 2：不会再出现 `state_update + changes:-`

构造一个 key 的重复 `new_value` 场景，确认：

* 底层 structured event outcome 变成 `no_observed_change`

* TemporalTrace 显示 `outcome: no_observed_change | changes: -`

* EntityState 仍保留全部重复值

### 验证 3：导航 entity 提取更稳定

构造：

* `go to drawer 1`

* `go to countertop 1`

* `go to cabinet 2`

确认结构化结果里更稳定地得到：

```text
entity = drawer 1 / countertop 1 / cabinet 2
act_type = navigate
```

而不再频繁落成 `entity = agent`。
