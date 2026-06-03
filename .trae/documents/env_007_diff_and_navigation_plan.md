# env\_007 diff 与 delta 提取修复计划（最终简化版）

## 用户确认后的最终目标

这次按你的最新反馈，把两件事都简化到最直接的版本：

1. **diff 图直接展示当前时间窗口内的所有事件**。

   * 有变化：显示变化

   * 无变化：显示无变化

   * 不再只挑“有变化的事件”

2. **delta 直接交给小模型提取**。
   让模型输出：

   * `key`

   * `old_value`

   * `new_value`

   其中：

   * 如果 `old_value` 不确定，就输出 `unknown`

   * 图中不要显示 `unknown`

   * 后面再加一层 harness 做防护，避免模型乱提取

这版不再搞复杂的规则注入式 location delta，而是以模型提取为主、harness 校验为辅。

***

## 问题 1：diff 图为什么会误导模型

当前 [diff.py](file:///home/Administrator/memcompiler/agent_system/view_compiler/extractors/diff.py#L112-L125) 里是：

```python
candidates = [s for s in scored if s["magnitude"] > 0]
```

这会导致：

* 当前时间窗口内，只有“有变化”的事件被显示

* 无变化事件全部丢失

* 模型在 step\_017 / step\_018 里就只能一直看到 step 14

所以这次就按你的说法直接改：

### 新规则

在 diff 的当前时间窗口内：

* **所有事件全部展示出来**

* 有 `delta_s` 的，显示 before / after

* 没有 `delta_s` 的，显示：

  * `outcome: no_change` / `unproductive_repeat`

  * `changes: -`

这样模型看到的是完整窗口，而不是被筛过的“只有变化的历史亮点”。

***

## 问题 2：delta 怎么提取，为什么 `go to desk 1` 现在是 `changes: -`

### 当前问题

现在的 delta 处理方式还是偏“后验过滤”：

* 模型提一点

* 事件流层再做白名单限制

* 导致错误变化被去掉后，正确变化也经常没有补上

* 所以像 `go to desk 1` 最后就会变成 `changes: -`

### 这次改法

按你的要求，delta 提取这一步直接交给小模型：

模型输出统一格式：

```json
{
  "delta_s": [
    {"key": "current_location", "old_value": "shelf 1", "new_value": "desk 1"}
  ]
}
```

如果 old value 不确定：

```json
{
  "delta_s": [
    {"key": "current_location", "old_value": "unknown", "new_value": "desk 1"}
  ]
}
```

然后渲染时：

* `old_value == "unknown"` 就不要显示 before

* `new_value == "unknown"` 也不要显示 after

* 但 `key` 本身和已知值仍可显示

这样 `go to desk 1` 这种动作就有机会直接由模型提取出：

* `current_location: shelf 1 -> desk 1`

* 或者至少 `current_location: unknown -> desk 1`

而不是靠后面硬补。

***

## harness 防护怎么做

你也提到可以加点 harness，这里我会把它设计成**轻量防护层**，而不是重新把规则系统搞复杂。

### harness 的职责

模型提取是主流程，但后处理要拦住明显错误：

1. **空 key 过滤**

   * key 为空就丢弃

2. **完全未知过滤**

   * `old_value == unknown` 且 `new_value == unknown` 的 delta 直接丢弃，显示为no change，

3. **观察动作保护**

   * `look / examine / inspect` 默认不接受 delta

   * 除非后续你明确想放开

4. **导航动作基本约束**

   * `go to / goto / move to` 优先接受 location/current\_location 相关 key

   * 明显不合理的 `closed -> open`、`container state` 这类仍然过滤

5. **重复状态保护**

   * 如果 `new_value` 和状态缓存一致，则视为无新变化，丢弃

6. **unknown 显示保护**

   * unknown 可以保留在结构化事件里

   * 但渲染时不显示 unknown 文本

### 这层 harness 的定位

* 不负责“生成 delta”

* 只负责挡住明显错误、重复和脏输出

* 主体语义仍然由小模型提取

***

## 实施方案

### 第 1 步：改 diff extractor

文件：`agent_system/view_compiler/extractors/diff.py`

* 不再只保留 `magnitude > 0`

* 直接展示时间窗口内的全部事件

* 有变化和无变化都进入 entries

### 第 2 步：改 diff renderer

文件：`agent_system/view_compiler/renderers/diff_renderer.py`

* 对 `deltas=[]` 的事件正常渲染

* 显示 `changes: -`

* 文本里不要把无变化事件省掉

* 对 `unknown` 不显示具体 before/after 文本

### 第 3 步：改 annotator prompt，让小模型直接提 delta

文件：`agent_system/event_stream/annotator.py`

prompt 明确要求模型输出：

* `key`

* `old_value`

* `new_value`

并明确说明：

* old/new 不确定就输出 `unknown`

* 导航动作优先提 location/current\_location

* 观察动作默认不要输出 delta

* 只提当前事件能直接支持的变化

### 第 4 步：在事件流层保留轻量 harness

文件：`agent_system/event_stream/event_stream.py`

保留一个轻量 `_validate_deltas(...)`：

* 过滤空 key

* 过滤全 unknown

* 过滤观察动作 delta

* 过滤导航动作中明显错误的非 location delta

* 过滤重复状态

但不再尝试手工构造复杂 delta。

### 第 5 步：更新渲染显示规则

文件：

* `agent_system/view_compiler/extractors/diff.py`

* `agent_system/view_compiler/renderers/diff_renderer.py`

* 如有必要：`timeline.py`

规则：

* `unknown` 不在图中直接显示

* 有已知 old/new 才显示 before/after

* 如果只有 new\_value 已知，也可以只显示 after

* 如果都不可显示，就回退成 `changes: -`

### 第 6 步：更新 planner prompt

文件：`scripts/evaluate_memcompiler_planner_alfworld.py`

把图像说明改成：

* 下方 diff 图展示当前时间窗口内的全部事件

* 包括有变化和无变化事件

* 无变化事件是避免重复动作的重要证据

### 第 7 步：验证

重点检查：

#### `env_007/step_017.png` / `step_018.png`

* diff 图中应出现时间窗口内所有事件

* step 14 之外，step 15/16/17/18 也都显示

* 无变化事件明确显示 `changes: -`

#### `env_007/step_009.png`

* `go to desk 1` 不再机械地显示 `changes: -`

* 如果模型能提取 location delta，就显示位置变化

* 如果 old value 不确定，则 old 显示省略或不展示 `unknown`

***

## 关键文件

1. `agent_system/view_compiler/extractors/diff.py`
2. `agent_system/view_compiler/renderers/diff_renderer.py`
3. `agent_system/event_stream/annotator.py`
4. `agent_system/event_stream/event_stream.py`
5. `scripts/evaluate_memcompiler_planner_alfworld.py`

***

## 预期结果

修完后：

### 对 diff 图

* 当前时间窗口内的所有事件都会显示

* 有变化显示变化

* 无变化显示无变化

* 模型不再只看到旧的 step 14 变化

### 对 delta 提取

* 以小模型直接输出 `key / old_value / new_value` 为主

* old/new 不确定时允许输出 `unknown`

* 图中不显示 `unknown`

* harness 只负责防止明显错误和重复状态污染结果

