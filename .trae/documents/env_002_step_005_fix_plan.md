# env\_015 step\_018 问题修复计划（修正版）

## 用户最新澄清

针对 `results/memcompiler_planner_views/env_015/step_018.png`，当前图实际上不是两段，而是三段：

1. 顶部：recent trace（最近 4 步历史）
2. 中部：timeline 风格标签条
3. 底部：diff 图

你的要求不是删掉顶部 recent trace，而是：

* **删掉中间的 timeline 图**

* **把中间 timeline 里的标签信息（ outcome ）融入到底部 diff 图里**

这点我前一版理解错了，这里修正。

***

## 仍需解决的三个问题

### 问题 1：`use desklamp 1` 出现 2 次 success

已确认根因：

1. `refresh_tags()` 现在只接收 `goal`，没有把 `result` 真正用于判断“是否命中目标相关进展”。
2. `_classify_outcome()` 仍会把重复的 `use desklamp 1` 判成 `OutcomeType.SUCCESS`。
3. 事件流层当前只增加了 `repeat_count` 和 `unproductive_repeat`，但没有在重复时重写最终展示结果。

所以会出现：

* 第一次 `use desklamp 1` → success

* 第二次 `use desklamp 1` → 仍 success

* 第三次以后 → 虽然有 `unproductive_repeat`，但 success 语义并没有真正被压掉

### 问题 2：重复 `use desklamp 1` 仍持续有 changes

已确认根因：

1. 现在 `delta_s` 主要依赖模型输出。
2. 事件流层还没有做“状态一致性校验”。
3. 因此如果模型每次都继续输出类似 `desklamp 1: off -> on`，系统就会照单全收。
4. 渲染层只是展示 `delta_s`，所以你就一直看到 `changes`。

也就是说，问题不只是 prompt，而是**系统层没有做 post-check**：

* 如果灯已经是 `on`

* 再次 `use desklamp 1`

* 即使模型继续说有变化，系统也应该把这条变化过滤掉

### 问题 3：中间 timeline 还存在

已确认根因：

目前渲染结果是三段式组合：

* 顶部 recent trace：来自 `recent_trace_rendering.py`

* 中部 timeline：来自 timeline extractor / renderer

* 底部 diff：来自 diff extractor / renderer

你的要求是：

* 保留顶部 recent trace

* 删除中部 timeline

* 把 timeline 中的标签信息直接内联到底部 diff 卡片中

所以本次不是“删掉双图”，而是“把三段式改成两段式”：

* 上：recent trace

* 下：增强版 diff

***

## 新的正确重构目标

## 目标 A：把 success / unproductive\_repeat 变成稳定的最终展示语义

### 设计

增加一个明确的最终展示字段，例如：

* `display_outcome`

规则统一在事件流层收口：

1. `(action, object)` 第 1 次，且 result/observation 与 goal 相关 → `display_outcome = success`
2. 第 2 次重复 → 不再继续展示 success，可降为 `no_change`
3. 第 3 次及以后 → `display_outcome = unproductive_repeat`

这样 renderer 只读 `display_outcome`，不再从 `outcome_type + tags` 自己猜。

### 要修改的文件

* `agent_system/event_stream/events.py`

* `agent_system/event_stream/event_stream.py`

* `agent_system/view_compiler/renderers/timeline_renderer.py`

* `agent_system/view_compiler/renderers/diff_renderer.py`

***

## 目标 B：给模型生成的 changes 增加事件流级状态校验

### 设计

强调事件的obeservation经过action后若仍然与reult一致，则是没有`delta_s。`保留“changes 由模型提取”的方向，但增加状态缓存：

* key: `entity + attribute`

* value: 最近一次确认后的状态值

事件流层处理逻辑：

1. 模型产出 `delta_s`
2. 逐条校验：

   * 如果 `new_value` 与缓存状态一致，则视为无新变化

   * 如果是重复 `use/toggle`，且状态没变，就丢弃 delta
3. 只有通过校验的 delta 才进入 diff 渲染
4. 若全部 delta 被丢弃，则该事件 `changes = -`

### 要修改的文件

* `agent_system/event_stream/event_stream.py`

* `agent_system/event_stream/annotator.py`

***

## 目标 C：删除中间 timeline，把标签融到底部 diff

### 设计

中间 timeline 当前承担的信息是：

* Step

* action

* entity

* outcome

* changes

底部 diff 当前只显示：

* Step

* entity

* before / after

本次要把 timeline 的标签头信息合并到 diff：

### 改造后的 diff 卡片建议结构

每张 diff 卡片顶部显示一行摘要：

```text
Step 18 | action: use desklamp 1 | outcome: unproductive_repeat | changes: -
```

下面再显示 before / after：

```text
desklamp 1 before: on
desklamp 1 after: on
```

或者如果无有效 changes：

```text
Step 18 | action: use desklamp 1 | outcome: unproductive_repeat | changes: -
No new validated state change.
```

### 结果结构改成两段式

最终整张图改为：

1. 顶部：recent trace（保留）
2. 底部：增强版 diff（融合 timeline 标签）

中间 timeline 整段删除。

### 要修改的文件

* `scripts/evaluate_memcompiler_planner_alfworld.py`

  * 调整组合逻辑，不再把 timeline 和 diff 同时拼进去

* `agent_system/view_compiler/extractors/diff.py`

  * 让 diff entries 带上 action / outcome / changes 摘要字段

* `agent_system/view_compiler/renderers/diff_renderer.py`

  * 在 diff 卡片头部直接渲染这些标签

* 如有必要：

  * `agent_system/view_compiler/compiler.py`

  * 或当前负责组合多段图像的脚本逻辑

***

## 目标 D：强化模型 prompt，但不只依赖 prompt

### 设计

prompt 仍然要加强，但它只是第一层：

新增约束：

1. `look/examine/inspect` 是观察动作，默认 `delta_s=[]`
2. `use/toggle` 只有当结果明确说明“状态从 A 变到 B”时才可输出 delta
3. 如果结果只是在重复描述当前状态，不得输出新 delta
4. 如果对象在当前上下文里已经是该状态，不得再次输出同一变化

但是即便 prompt 强化后，系统层仍然要做状态校验，避免模型重复产出时直接污染渲染。

***

## 实施步骤

### 第 1 步：修正最终结果字段

* 给 `StructuredEvent` 增加 `display_outcome`

* 在 `event_stream.append()` 中统一计算：

  * 首次命中 → success

  * 第二次重复 → no\_change/空

  * 第三次及以后 → unproductive\_repeat

### 第 2 步：增加 delta 状态校验层

* 在 `EventStream` 增加状态缓存

* 对模型给出的 `delta_s` 做 post-check

* 过滤掉重复状态和观察类假变化

### 第 3 步：强化 phi prompt

* 进一步约束 look / use / toggle 的 delta 生成规则

* 明确“重复描述状态不等于产生新变化”

### 第 4 步：删除中间 timeline 段

* 修改最终图像组合逻辑

* 不再单独渲染 timeline 条带

### 第 5 步：增强 diff 卡片

* 在 diff 卡片头部合并显示：

  * step

  * action

  * entity

  * outcome

  * changes

* 把 timeline 语义完全吸收进 diff

### 第 6 步：验证

重点检查 `env_015/step_018.png`：

1. 顶部 recent trace 仍保留
2. 中间 timeline 消失
3. 底部 diff 卡片带有 timeline 的标签信息
4. `use desklamp 1` 不再出现两次 success
5. 重复 use 时不再持续显示虚假的 changes
6. 第 3 次及以后显示 `unproductive_repeat`

***

## 关键文件清单

1. `agent_system/event_stream/events.py`
2. `agent_system/event_stream/event_stream.py`
3. `agent_system/event_stream/annotator.py`
4. `agent_system/view_compiler/extractors/diff.py`
5. `agent_system/view_compiler/renderers/diff_renderer.py`
6. `agent_system/view_compiler/renderers/timeline_renderer.py`
7. `scripts/evaluate_memcompiler_planner_alfworld.py`
8. 如有必要：负责最终组合三段图的脚本/函数

***

## 预期结果

修复后这类图将变成：

* 上半部分：最近 4 步历史

* 下半部分：增强版 diff 图

  * 卡片头部直接显示 `action / entity / outcome / changes`

  * 不再单独存在中间的 timeline 段

* 第一次 `use desklamp 1`：可显示 success + 有效 changes

* 第二次重复 `use desklamp 1`：不再显示 success

* 第三次及以后：显示 `unproductive_repeat`

* 如果灯已经是 `on`，重复 use 不再继续显示新的 changes

