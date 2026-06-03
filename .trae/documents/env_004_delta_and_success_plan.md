# env\_004 delta 与 success 判定修复计划

## 这次问题的直接结论

你指出的两个问题都成立，而且这次我已经能明确说出为什么会这样。

### 问题 1：`step_015.png` 里现在什么变化都没显示出来

这不是简单的“模型没提出来”，而是当前链路把 delta 限制得太重了：

1. 现在小模型被要求输出 `key + old_value + new_value`
2. 事件流层又有一层 harness 过滤
3. diff renderer 还默认更偏向展示 before/after

结果就是：

* 只要 `old_value` 不稳定

* 或者 key/value 被 harness 判掉

* 最后图上就退化成 `changes: -`

所以你说得对，这里应该继续简化：

## 新规则（delta 提取）

以后不再要求模型稳定提取 old value。
只要求模型输出：

* `key`

* `new_value`

如果 `new_value == unknown`：

* 直接视为 `no change`

* 图中显示 `changes: -`

换句话说，delta 的核心语义变成：

* **这个动作后，和当前任务/当前对象相关的“新状态值”是什么**

* 而不是强行要求模型恢复一个可信的 `old -> new` 迁移链

### diff 图的显示方式也对应简化

底部 diff 卡片改成显示：

```text
entity key -> new_value
```

例如：

```text
desklamp 1 power -> on
current_location -> desk 1
```

如果 `new_value == unknown`：

* 不显示这条 delta

* 如果该事件所有 delta 都是 unknown，就整张卡片显示 `changes: -`

这样可以大幅减少现在这种“因为 old value 不可信，结果整个变化都显示不出来”的问题。

***

### 问题 2：success 判断被 `desk` / `desklamp` 误伤

这个根因我也已经确认了。

当前 [events.py](file:///home/Administrator/memcompiler/agent_system/event_stream/events.py#L183-L212) 里 `success` 的判断仍然是：

* 把 goal 按词切开

* 把 result 按词切开

* 做简单词交集

这就会导致：

* goal 里有 `desklamp`

* result/observation 里有 `desk`

* 因为 token overlap 机制太粗糙，就会产生误判

你说的完全对：
**这里不该继续做字符串近似匹配，而应该在每个任务开始时，先用小模型提取“任务描述里真正相关的实体”，再做精准匹配。**

***

## 新的 success 判定方案

### 目标

在每个任务开始时，让小模型先从 `task_goal` 中提取：

* 与任务相关的实体

* 并且这些实体必须真的出现在任务描述中

例如：

* `look at cd under the desklamp`
  模型输出：

  * `cd`

  * `desklamp`

然后后续 success 判断时：

* 只和这组“任务目标实体”做精准匹配

* 不再靠简单分词交集

### 匹配规则

1. 每个 episode / task 开始时提取一次目标实体列表
2. 存入该任务的 metadata / context 中
3. 后续对每个事件判断 success 时：

   * result / observation / action 中如果出现这些目标实体之一，才允许进入 success 判断

   * 否则不标 success
4. 精准匹配时：

   * `desklamp` 不应匹配 `desk`

   * `cd 1` 不应匹配任意 `desk 1`

   * 只允许完整实体匹配或模型给出的标准化实体匹配

这样就能避免你在 `step_004.png` 里看到的那种“目标是 desklamp，结果 desk 也被当成 success 证据”的问题。

***

## 这次计划的核心改法

## 目标 A：delta 改成只提 `key + new_value`

### 修改方向

文件：`agent_system/event_stream/annotator.py`

prompt 改成要求模型输出：

```json
{
  "delta_s": [
    {"key": "power", "new_value": "on"},
    {"key": "current_location", "new_value": "desk 1"}
  ]
}
```

不再强制要求 old value。

如果不确定：

```json
{"key": "power", "new_value": "unknown"}
```

### 事件流层 harness

文件：`agent_system/event_stream/event_stream.py`

轻量校验改成：

1. key 为空 → 丢弃
2. `new_value == unknown` → 视为 no change
3. 观察动作默认不接受 delta
4. 导航动作优先只接受 `location/current_location`
5. 明显错误的导航类非 location delta 继续过滤
6. 如果 `new_value` 与状态缓存一致，也可视为无新变化

注意：

* 这次不再围绕 old/new 做复杂判断

* harness 只盯 key 和 new\_value

***

## 目标 B：diff 图改成显示 `entity key -> new_value`

### 修改方向

文件：

* `agent_system/view_compiler/extractors/diff.py`

* `agent_system/view_compiler/renderers/diff_renderer.py`

显示逻辑改成：

* 如果 delta 有效：

  * 展示 `entity key -> new_value`

* 如果一个事件的所有 delta 的 `new_value` 都是 `unknown`：

  * 直接显示 `changes: -`

  * 正文显示 `No validated state change.`

例如：

```text
Step 15 | action: use desklamp 1 | entity: desklamp 1 | outcome: success | changes: power
power -> on
```

或：

```text
Step 9 | action: go to desk 1 | entity: desk 1 | outcome: success | changes: current_location
current_location -> desk 1
```

如果 unknown：

```text
Step 9 | ... | changes: -
No validated state change.
```

***

## 目标 C：每个任务开始时先提取任务相关实体

### 修改方向

文件建议：

* `scripts/evaluate_memcompiler_planner_alfworld.py`

* 或 `agent_system/event_stream/annotator.py`

* 或事件流相关 task-context 存储位置

### 处理流程

1. 每个 task/episode 开始时
2. 用小模型对 `task_goal` 做一次结构化提取
3. 输出：

```json
{
  "task_entities": ["desklamp", "cd"]
}
```

1. 把它缓存到当前 episode context 中
2. 后续每个事件在做 success 判断时，只用这组 task entities 做精准匹配

### success 判断的新规则

文件：

* `agent_system/event_stream/events.py`

* 或 success 逻辑所在的调用处

从现在的：

* `_is_goal_relevant(goal, result)` 词交集

改成：

* `_is_task_entity_relevant(task_entities, result/action/observation)`

并使用完整实体匹配，而不是 substring 模糊匹配。

这样：

* `desklamp` 不会因为 `desk` 出现而误判 success

* `pencil 3` 不会因为 `desk 1` 出现而被误关联

***

## 实施步骤

### 第 1 步：改 annotator prompt

* delta 只提 `key + new_value`

* `new_value` 不确定时输出 `unknown`

* 不再要求 old value

### 第 2 步：改事件流 harness

* 校验逻辑从 old/new 对比收缩为 key/new\_value 防护

* `new_value == unknown` 直接按 no change 处理

### 第 3 步：改 diff renderer

* 显示方式改成 `entity key -> new_value`

* unknown 不显示

* 全 unknown 回退 `changes: -`

### 第 4 步：加入任务目标实体提取

* 每个 task 开始时调用小模型抽取 task entities

* 缓存到当前任务上下文

### 第 5 步：重写 success 判断

* 不再用 goal 字符串分词交集

* 改为基于 `task_entities` 的精准匹配

### 第 6 步：更新 prompt / 图例说明

* success 的定义更新成：命中了任务实体，而不是模糊词相关

* delta 的定义更新成：key -> new\_value

### 第 7 步：验证

重点验证：

#### `env_004/step_015.png`

* 不再出现“什么变化都没有显示”的情况

* 如果模型提取出 `power -> on` 或其他明确 new\_value，则图中正常显示

#### `env_004/step_004.png`

* goal 为 desklamp 时，desk 不应再被当作 success 命中

* success 只在真正命中任务相关实体时出现

***

## 关键文件

1. `agent_system/event_stream/annotator.py`
2. `agent_system/event_stream/event_stream.py`
3. `agent_system/view_compiler/extractors/diff.py`
4. `agent_system/view_compiler/renderers/diff_renderer.py`
5. `agent_system/event_stream/events.py`
6. `scripts/evaluate_memcompiler_planner_alfworld.py`

***

## 预期结果

修完后：

### 对 delta

* 小模型只提 `key + new_value`

* 不再因为 old value 不稳定导致整个变化丢失

* diff 图显示 `entity key -> new_value`

* `unknown` 不显示，unknown 等价于 no change

### 对 success

* 每个任务先提取任务相关实体

* success 只基于这些实体精准匹配

* `desklamp` 不会再被 `desk` 误伤

