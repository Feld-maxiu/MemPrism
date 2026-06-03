# Plan: TemporalTrace 隐藏重复 new\_value + 全局去掉 success 标签

## 目标

严格按你的要求做两件事：

1. **TemporalTrace 的 changes 显示去重**：
   如果某个 key 的 `new_value` 和它上一次出现的 `new_value` 一样，那么这一次在 TemporalTrace 里**不显示**这个 key 的 change。

   * 这里只影响 **TemporalTrace 的显示**

   * **不改、不删底层** **`delta_s`** **数据**

   * 所有 `new_value` 仍然完整保存在事件流里，因此 EntityState 仍然能显示全部值

2. **全局去掉 success 标签**：
   按你要求使用 **方案 B**，直接从 `StructuredEvent.refresh_tags()` 中删除 `success` 的生成逻辑。

   * 以后不再生成 `display_outcome = "success"`

   * 也不再往 tags 里加 `success`

   * 这样全系统都不会再看到 `success`

***

## 关键理解（按你的要求）

你强调的是：

> “我只是让你不显示 new value 等于上次的 new value，但是这些 new value 都还得保存下来，因为 entitystate 要显示所有 new value。”

我完全理解，这意味着：

* **EventStream / StructuredEvent / delta\_s：不动**

* **EntityStateExtractor：不动**

* **TemporalTraceExtractor：只在构造** **`rec["delta_keys"]`** **这个展示字段时做过滤**

也就是说，同一个 event 的 `delta_s` 里即使有：

```python
{"key": "cabinet 1", "new_value": "closed"}
```

如果上一次 `cabinet 1` 的 `new_value` 也是 `closed`：

* `delta_s` 仍然保留在 event 里

* EntityState 仍然能看到它

* 只是 TemporalTrace 那一行的 `changes` 不再显示 `cabinet 1->closed`

***

## 改动 1：TemporalTrace 只隐藏重复的 new\_value 显示，不改底层保存

**文件**: `agent_system/view_compiler/extractors/timeline.py`

### 当前逻辑

当前 `extract()` 在构造 TemporalTrace record 时，直接把每个 delta 转成 `rec["delta_keys"]`：

```python
for sd in delta_s:
    key = self._safe_get(sd, "key", "")
    if key:
        old_value = self._safe_get(sd, "old_value", None)
        new_value = self._safe_get(sd, "new_value", None)
        if old_value is not None and new_value is not None:
            rec["delta_keys"].append(f"{key}: {old_value} -> {new_value}")
        elif new_value is not None:
            rec["delta_keys"].append(f"{key}->{new_value}")
        else:
            rec["delta_keys"].append(key)
```

### 修改原则

增加一个只在 TemporalTrace extractor 内部使用的本地字典：

```python
last_new_value_by_key: Dict[str, Any] = {}
```

用来记录：

* 到当前为止，每个 key 最近一次出现的 `new_value`

### 修改后的逻辑

```python
last_new_value_by_key: Dict[str, Any] = {}

for i, ev in enumerate(events):
    ...
    delta_s = self._safe_get(ev, "delta_s", [])
    if delta_s:
        for sd in delta_s:
            key = self._safe_get(sd, "key", "")
            if not key:
                continue

            old_value = self._safe_get(sd, "old_value", None)
            new_value = self._safe_get(sd, "new_value", None)

            if new_value is not None:
                prev_value = last_new_value_by_key.get(str(key))
                if prev_value == new_value:
                    last_new_value_by_key[str(key)] = new_value
                    continue
                last_new_value_by_key[str(key)] = new_value

            if old_value is not None and new_value is not None:
                rec["delta_keys"].append(f"{key}: {old_value} -> {new_value}")
            elif new_value is not None:
                rec["delta_keys"].append(f"{key}->{new_value}")
            else:
                rec["delta_keys"].append(key)
```

### 为什么这样改符合你的要求

因为：

* 只影响 `rec["delta_keys"]`

* 不会修改 `ev.delta_s`

* EntityState 仍从原始 `delta_s` 读取全部值

***

## 改动 2：全局删除 success 标签（方案 B）

**文件**: `agent_system/event_stream/events.py`

### 当前逻辑

在 [refresh\_tags()](file:///home/Administrator/memcompiler/agent_system/event_stream/events.py#L209-L214) 中：

```python
if self.repeat_count >= 3:
    self.display_outcome = "unproductive_repeat"
    tags.add("unproductive_repeat")
elif self.repeat_count == 1 and self.task_entities and self._is_task_entity_relevant(result):
    self.display_outcome = "success"
    tags.add("success")
elif self.display_outcome:
    tags.add(self.display_outcome)
```

### 修改后

直接删除 `success` 分支，改为：

```python
if self.repeat_count >= 3:
    self.display_outcome = "unproductive_repeat"
    tags.add("unproductive_repeat")
elif self.display_outcome:
    tags.add(self.display_outcome)
```

### 结果

* 不再生成 `display_outcome = "success"`

* 不再生成 `tags.add("success")`

* `outcome_label()` 自然也就不会再显示 `success`

因为 tags 里已经不会有它了。

***

## 改完后，对你这张 step\_013 图的预期效果

从现在的：

```text
Step 8  | ... | outcome: state_update | changes: location->cabinet 1, cabinet 1->closed
Step 9  | ... | outcome: no_observed_change | changes: cabinet 1->closed
Step 10 | ... | outcome: no_observed_change | changes: cabinet 1->closed
Step 11 | ... | outcome: state_update | changes: cabinet 1->open
Step 12 | ... | outcome: success | changes: location->countertop 1
Step 13 | ... | outcome: success | changes: held_object->glassbottle 1, location->countertop 1
```

变成：

```text
Step 8  | ... | outcome: state_update | changes: location->cabinet 1, cabinet 1->closed
Step 9  | ... | outcome: no_observed_change | changes: -
Step 10 | ... | outcome: no_observed_change | changes: -
Step 11 | ... | outcome: state_update | changes: cabinet 1->open
Step 12 | ... | outcome: state_update | changes: location->countertop 1
Step 13 | ... | outcome: state_update | changes: held_object->glassbottle 1
```

同时：

* EntityState 仍然保留 Step 9/10 的 `cabinet 1->closed`

* EntityState 仍然保留 Step 13 的 `location->countertop 1`

* 只是 TemporalTrace 不再重复显示这些没变的 `new_value`

***

## 验证

### 验证点 1：TemporalTrace 隐藏重复 new\_value

构造：

```python
events = [
  {'delta_s': [{'key': 'cabinet 1', 'new_value': 'closed'}]},
  {'delta_s': [{'key': 'cabinet 1', 'new_value': 'closed'}]},
  {'delta_s': [{'key': 'cabinet 1', 'new_value': 'open'}]},
]
```

预期 Timeline records：

```text
Step 1: cabinet 1->closed
Step 2: -
Step 3: cabinet 1->open
```

### 验证点 2：EntityState 不受影响

同样的 events 送进 EntityStateExtractor，仍然能看到：

```text
cabinet 1: closed -> closed -> open
```

### 验证点 3：success 消失

构造原本会命中 task entity 的 event，调用 `refresh_tags()` 后确认：

* tags 里没有 `success`

* `display_outcome` 不再是 `success`

***

## 涉及文件

| 文件                                                  | 改动                                                |
| --------------------------------------------------- | ------------------------------------------------- |
| `agent_system/view_compiler/extractors/timeline.py` | 仅在 TemporalTrace 展示层按 key 隐藏重复的 `new_value`       |
| `agent_system/event_stream/events.py`               | 删除 `success` 标签和 `display_outcome = "success"` 逻辑 |

