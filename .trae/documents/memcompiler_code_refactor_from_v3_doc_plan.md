# 计划：根据新文档重构 MemCompiler 代码

## 目标

根据已修改的 `MemCompiler_V3.md`，将代码中的核心定义从：

* 5 个视图类型：`Timeline / StateTable / ActionOutcome / CausalChain / Diff`

* 6 类 outcome：`SUCCESS / FAILURE / NO_CHANGE / STATE_CHANGE / EXCEPTION / UNKNOWN`

* 180 维动作空间

重构为：

* 4 个视图类型：`TemporalTrace / ActionEffect / EntityState / DependencyChain`

* 3 类核心 outcome 语义：`exception / state_update / no_observed_change`

* 4 类 outcome filter：`all / exception / state_update / no_observed_change`

* 144 维动作空间

同时保持现有项目可运行，并尽量减少对训练/评测脚本的破坏。

***

## 一、影响范围梳理

### 1. 视图类型系统

核心文件：

* `agent_system/view_compiler/view_types.py`

* `agent_system/view_compiler/compiler.py`

* `agent_system/view_compiler/__init__.py`

直接影响：

* `ViewType` 枚举从 5 类改为 4 类

* canonical 名称、alias、action index、action space size 从 180 改为 144

* `ALL_VIEW_ACTIONS`、`get_action_space_description()`、`get_action_by_index()`、测试断言都要同步改

### 2. extractor / renderer 层

核心文件：

* `agent_system/view_compiler/extractors/*.py`

* `agent_system/view_compiler/renderers/*.py`

* `agent_system/view_compiler/renderers/__init__.py`

* `agent_system/view_compiler/extractors/__init__.py`

直接影响：

* `TimelineExtractor` → `TemporalTraceExtractor`

* `StateTableExtractor` → `EntityStateExtractor`

* `ActionOutcomeExtractor` → `ActionEffectExtractor`

* `CausalChainExtractor` → `DependencyChainExtractor`

* `DiffExtractor` 删除

* 对应 renderer 也需要同步重命名或至少重绑定

注意：
这里不一定必须改文件名，但代码导出接口、类名、编译器注册表必须对齐新语义。

### 3. outcome 类型系统

核心文件：

* `agent_system/event_stream/events.py`

* `agent_system/event_stream/annotator.py`

* `agent_system/event_stream/event_stream.py`

* `agent_system/view_compiler/view_types.py`

* `agent_system/view_compiler/renderers/base.py`

* `agent_system/view_planner/encoder.py`

直接影响：

* `OutcomeType` 需要从旧 Flag 体系改为新的语义体系

* 当前代码把 `STATE_CHANGE` 作为附加 bit，这与新文档“3 类互斥 outcome”冲突

* `SUCCESS / FAILURE / UNKNOWN` 的语义要移除或折叠

* success 不再是 outcome\_type，而是 tag / display outcome / task relevance 逻辑

这是整个改动里最敏感的部分。

### 4. 训练与 planner

核心文件：

* `agent_system/view_planner/planner.py`

* `agent_system/view_planner/encoder.py`

* `agent_system/view_planner/training/bc_trainer.py`

* `agent_system/view_planner/training/joint_trainer.py`

* `agent_system/view_planner/training/candidate_verification.py`

* `agent_system/view_planner/training/offline_labeler.py`

* `agent_system/view_planner/training/teacher.py`

* `scripts/train_memcompiler_view_planner.py`

* `scripts/generate_memcompiler_distill_data.py`

直接影响：

* 所有 `180` 维分布、cost vector、logits 维度改为 `144`

* teacher prompt 里的 view type 描述必须更新

* offline\_labeler 中基于 `FAILURE / SUCCESS / STATE_CHANGE` 的启发式要重写

* planner 的输出空间和测试都要同步改

### 5. agent / 脚本 / smoke test / integration test

核心文件：

* `agent_system/memcompiler_agent.py`

* `scripts/smoke_memcompiler_view_training.py`

* `scripts/test_compiler_on_alfworld.py`

* `tests/test_view_compiler.py`

* `tests/test_view_planner.py`

* `tests/test_memcompiler_integration.py`

直接影响：

* fallback 默认视图要从 Timeline 改为 TemporalTrace

* 所有旧 view type 名称、旧 action size、旧 outcome filter 都要改

* integration test 名称和断言要从 180 → 144

***

## 二、推荐实施策略

这次改动建议按“先建兼容层，再替换调用点，最后删除旧语义”的顺序做，避免一次性硬切换导致全项目失稳。

### 阶段 A：重构 ViewType 与动作空间

目标：先把 180 → 144 和 5 类型 → 4 类型完成。

具体步骤：

1. 修改 `view_types.py`

   * 新建 4 个枚举值：`TEMPORAL_TRACE / ACTION_EFFECT / ENTITY_STATE / DEPENDENCY_CHAIN`

   * 删除 `DIFF`

   * 更新 canonical label：`TemporalTrace / ActionEffect / EntityState / DependencyChain`

   * 更新 alias 映射

   * 更新 `ALL_VIEW_ACTIONS` 计数为 144

   * 更新断言与注释
2. 修改 `OutcomeFilter`

   * 从 `ALL / FAILURE / STATE_CHANGE / SUCCESS`

   * 改为 `ALL / EXCEPTION / STATE_UPDATE / NO_OBSERVED_CHANGE`
3. 更新 `ViewScope.to_scope_filter()`

   * 新 filter 映射到新的 outcome 语义

阶段 A 完成后，`planner.num_actions`、`ALL_VIEW_ACTIONS`、序列化接口都应已经变为 144。

### 阶段 B：重构 event outcome 语义

目标：让 `StructuredEvent.outcome_type` 与文档一致。

具体步骤：

1. 修改 `events.py`

   * 将 `OutcomeType` 改为只保留：

     * `EXCEPTION`

     * `STATE_UPDATE`

     * `NO_OBSERVED_CHANGE`

   * 明确 success 不再属于 outcome\_type
2. 修改 `annotator.py`

   * 重写 `_classify_outcome()` 的优先级与返回值

   * 原 `FAILURE / SUCCESS / UNKNOWN` 全部折叠到：

     * 环境异常 → `EXCEPTION`

     * 有有效 delta → `STATE_UPDATE`

     * 否则 → `NO_OBSERVED_CHANGE`

   * `_parse_outcome_type()` 的 alias 也要改
3. 修改 `event_stream.py`

   * 当前会用 delta 自动打上 `STATE_CHANGE` 标志，这部分要改成“直接归类为 STATE\_UPDATE 或 NO\_OBSERVED\_CHANGE”

   * 不能再保留 bitwise 叠加逻辑
4. 修改 `events.py` 中 `refresh_tags()`

   * success 继续作为 tag/display\_outcome，由 task entity relevance 驱动

   * unproductive\_repeat 保持 tag 逻辑

   * outcome tags 只来自新的 3 类 outcome

说明：
这一步需要把“outcome\_type 是互斥类目”与“success 是标签/展示信号”彻底拆开。

### 阶段 C：重构四类视图的 extractor / renderer 语义

目标：让代码输出结构与文档定义一致，而不是只改名字。

具体步骤：

1. `timeline.py` / `timeline_renderer.py`

   * 改为 `TemporalTrace`

   * 保留时间排序逻辑

   * 输出项必须明确包含：step/time、action、outcome\_type、optional delta
2. `action_outcome.py` / `action_outcome_renderer.py`

   * 改为 `ActionEffect`

   * 不能再是简单动作-结果配对

   * 必须按 `(action_type, entity)` 分组

   * 每组记录 `attempt 1 / attempt 2 / ...`
3. `state_table.py` / `state_table_renderer.py`

   * 改为 `EntityState`

   * 输出以 entity 为中心

   * 显示 `key -> new_value` 序列，而不是 old/new 表格
4. `causal_chain.py` / `causal_chain_renderer.py`

   * 改为 `DependencyChain`

   * 改造为“anchor event + linked previous events”模型

   * 需要引入 anchor 选择策略：

     * 最新事件

     * 最近 exception

     * 最近 no\_observed\_change

     * 最近 task entity 相关事件

     * 最近重复动作/实体事件
5. 删除 `diff.py` / `diff_renderer.py` 的主注册入口

   * 如果保留文件，需从编译器和导出列表中移除

说明：
这里最关键的是 `ActionEffect` 和 `DependencyChain`，它们的结构不只是换名，而是抽取逻辑本身要变。

### 阶段 D：修改 compiler 注册与对外导出

目标：让编译器真正使用新的 4 类视图。

具体步骤：

1. 修改 `compiler.py`

   * extractor registry 改成 4 类

   * renderer registry 改成 4 类

   * 删除 Diff 分支
2. 修改 `view_compiler/__init__.py`
3. 修改 `extractors/__init__.py`
4. 修改 `renderers/__init__.py`

### 阶段 E：修改 planner / training / teacher / labeler

目标：使训练数据、teacher prompt、planner 头维度都与新定义一致。

具体步骤：

1. 修改 `planner.py`

   * 所有 180-way 文案、注释、shape 假设改为 144
2. 修改 `bc_trainer.py` / `joint_trainer.py`

   * 所有 `q_T` / `action_costs` / `cost vector` 维度断言改为 144
3. 修改 `candidate_verification.py`

   * “180-way action index” 注释和去重逻辑改为 144
4. 修改 `teacher.py`

   * teacher prompt 中五类视图描述改为四类

   * `Diff` 删除

   * `ActionOutcome` / `StateTable` / `CausalChain` 语义更新为新定义
5. 修改 `offline_labeler.py`

   * 旧的 `FAILURE / SUCCESS / STATE_CHANGE` 启发式改为：

     * `EXCEPTION`

     * `STATE_UPDATE`

     * `NO_OBSERVED_CHANGE`

   * 旧 `OutcomeFilter.SUCCESS` 删除

### 阶段 F：修改脚本与测试

目标：让项目能通过基本回归验证。

具体步骤：

1. 脚本：

   * `scripts/train_memcompiler_view_planner.py`

   * `scripts/generate_memcompiler_distill_data.py`

   * `scripts/smoke_memcompiler_view_training.py`

   * `scripts/test_compiler_on_alfworld.py`
2. agent fallback：

   * `memcompiler_agent.py` 中默认视图从 Timeline 改成 TemporalTrace
3. 测试：

   * `tests/test_view_compiler.py`

   * `tests/test_view_planner.py`

   * `tests/test_memcompiler_integration.py`

   * 所有 180 → 144

   * 所有旧类型名/旧 outcome filter 全部替换

***

## 三、关键设计决策（实施时必须遵守）

### 决策 1：success 不是 outcome\_type

新文档已经明确：

* success 不属于 outcome\_type

* success 由 task entity 匹配逻辑判定

因此代码里必须统一为：

* outcome\_type 只表示环境可观察结果类型

* success/unproductive\_repeat 属于标签或 display outcome

### 决策 2：failure 不再作为独立基础 outcome

原来的 failure 语义过宽。新文档要求：

* 环境异常才是 `exception`

* 没有有效 delta、也无明显信息增益的是 `no_observed_change`

因此大部分过去的失败动作，在新体系里并不会是 `exception`，而会落入 `no_observed_change`。

### 决策 3：StateDiff 结构可暂时保留 old\_value 字段，但主逻辑不能依赖它

文档要求 EntityState 视图只需要 `key + new_value` 序列。

因此推荐：

* 暂时不强制删除 `StateDiff.old_value` 字段，避免影响太多历史代码

* 但所有新 extractor / renderer / 验证逻辑都不再依赖 old\_value

* 后续可再单独做一轮“old\_value 清理重构”

### 决策 4：优先“语义对齐”，不是“只做字符串替换”

尤其是：

* `ActionOutcome` → `ActionEffect`

* `CausalChain` → `DependencyChain`

不能只重命名类名，必须同步改抽取结构。

***

## 四、验证计划

代码实施后，至少执行以下验证：

### 1. 静态/单元验证

* 运行与 view compiler / planner 相关的测试

* 确认 `get_action_space_size() == 144`

* 确认 `ALL_VIEW_ACTIONS` 为 144

* 确认旧 `Diff` 不再出现在编译器注册表中

### 2. 训练接口验证

* 检查 `q_T` 维度断言、`action_costs` 维度断言全部改为 144

* smoke training 脚本至少能构建数据样本并通过前向 shape 检查

### 3. 事件流验证

* 构造样例事件流，验证 outcome\_type 只会落入：

  * `EXCEPTION`

  * `STATE_UPDATE`

  * `NO_OBSERVED_CHANGE`

* success 仍能作为 tag 出现

* unproductive\_repeat 仍能作为 tag 出现

### 4. 端到端视图验证

* 编译四类视图样例

* 检查：

  * TemporalTrace 是否展示 step/action/outcome/delta

  * ActionEffect 是否按 `(action_type, entity)` 聚合 attempt

  * EntityState 是否展示 key→new\_value 序列

  * DependencyChain 是否展示 anchor + linked events

***

## 五、建议的实际执行顺序

1. `view_types.py`：4 类视图 + 4 类 outcome filter + 144 action space
2. `events.py` / `annotator.py` / `event_stream.py`：outcome 语义重构
3. `compiler.py` + `__init__`：删除 Diff 注册
4. 四类 extractor / renderer：语义改造
5. planner / teacher / labeler / trainer：144 维与新语义同步
6. scripts 与 tests：全部回归修复
7. 最后统一跑测试与必要脚本验证

***

## 六、风险点

### 高风险

1. `OutcomeType` 目前是 Flag 组合语义，改成互斥类目后，很多 `&` 运算逻辑会失效
2. `offline_labeler` 和 `encoder` 依赖旧 outcome 分布统计，改动后可能影响训练特征
3. `ActionEffect` / `DependencyChain` 若只改名不改结构，会与文档定义继续背离

### 中风险

1. 旧训练数据中保存的 canonical `tau` 名称可能与新解析器不兼容
2. 测试样本大量使用 SUCCESS/FAILURE，需要统一替换

### 低风险

1. 文本注释、docstring、日志中的 180/旧名称更新

***

## 七、兼容性建议

为了避免完全破坏旧数据加载，推荐在 `view_action_from_dict()` 和 outcome 解析处保留一层兼容 alias：

* 旧 view type 字符串可以映射到新 view type

* 旧 outcome 文本可以折叠到新 outcome 类型

但注意：

* 兼容 alias 只用于“读旧数据”

* 新写出的 canonical 表示必须全部使用新名字

***

## 八、交付标准

当以下条件全部满足时，认为任务完成：

1. `ViewType` 已切换为 4 类
2. `OutcomeType` 语义与文档一致
3. 动作空间为 144
4. 编译器只注册四类视图
5. 四类视图抽取/渲染逻辑与文档一致
6. 训练/teacher/labeler/脚本/测试全部同步
7. 基本测试与 shape 验证通过

