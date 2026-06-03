# Encoder 与 Planner 问题修复计划

## 目标

解决当前 MemCompiler 中 encoder、planner 与 agent 集成链路的关键问题，使视图规划真正接入有效输入，并保证实现可训练、可复现、可验证。

## 问题归类

### P0：必须优先修复
1. `MemCompilerAgent` 中 `obs_embed` 与 `goal_embed` 被硬编码为零向量，导致 planner 无法使用 observation 与 task goal。
2. `extract_global_stats()` 使用 Python 原生 `hash()` 生成 `recent_entity_hash`，导致跨进程不可复现。
3. 当前缺少真正的 observation / goal 编码通路，设计上依赖的 frozen text encoder 未接入。

### P1：高优先级结构问题
1. `EventWindowSummarizer` 输出过于稀疏，信息密度不足。
2. encoder 的输入统计特征过少，难以支撑 144 类联合动作判别。
3. planner 的接口同时暴露 joint logits 与 marginal logits，容易被误用。
4. planner 中遗留 `head_entity` 辅助头，但其职责与当前设计文档不完全一致。

### P2：训练与验证缺口
1. 需要补齐与当前模块兼容的最小训练入口或至少提供可用于单元测试/集成测试的前向链路。
2. 需要增加针对 encoder、planner、agent 集成的测试，避免后续再次退化为零输入或非确定性行为。

## 实施原则

1. 先打通正确的数据通路，再做结构优化。
2. 优先修复会导致系统“看不见任务/观测”的问题。
3. 所有新增编码与统计逻辑必须保持确定性。
4. 尽量复用现有模块风格，不引入文档中未使用的新型外部依赖。
5. 每一步修改后都要有可验证结果，最终执行测试、lint 与 typecheck。

## 具体实施步骤

### 阶段一：补齐 encoder 的真实输入链路
1. 审查项目中是否已有可复用的文本编码器、embedding 工具或摘要编码模块。
2. 若已有现成编码组件：
   - 复用该组件为 observation 与 task goal 生成稳定的向量表示。
   - 在 `MemCompilerAgent` 中替换零向量占位逻辑。
3. 若项目内没有现成编码组件：
   - 实现一个最小、确定性的文本特征编码方案，作为 frozen text encoder 的工程替代。
   - 要求该编码方案不依赖外部在线服务，并保证同一输入始终得到相同输出。
4. 调整 `MemCompilerAgent._predict_view_action()`，确保 observation、goal、window_summary、global_stats 四类输入都进入 encoder。
5. 增加对空 observation、空 goal、非字符串 observation 的兼容处理。

### 阶段二：修复 encoder 的确定性与特征质量
1. 将 `extract_global_stats()` 中的 `hash()` 替换为确定性哈希实现。
2. 明确并统一全局统计特征的维度与顺序，避免 `extract_global_stats()`、`_stats_to_tensor()`、`stats_proj` 三处出现隐式不一致。
3. 重构 `EventWindowSummarizer`：
   - 减少无意义 padding；
   - 提升时间窗口内动作、结果、实体、状态变化等特征密度；
   - 补充更能支持 scope / view-type 判别的统计，例如最近连续失败次数、最近连续无变化次数、最近状态更新密度等。
4. 评估 `ViewEncoder` 是否保持 Transformer 架构：
   - 若项目已有相似轻量 Transformer 模式，则保留并仅优化输入；
   - 若当前实现明显空转，则改为更合适的轻量 MLP/融合结构。
5. 保证 encoder 输出维度与 planner 输入维度保持一致，并补充相应断言或测试。

### 阶段三：清理 planner 设计与接口
1. 审查项目中所有 planner 调用点，确认实际训练/推理使用的是 joint action 分布而非 marginal logits。
2. 调整 `ViewPlanner` 接口，使“训练主接口”和“诊断接口”职责更清晰：
   - 保留 joint logits/probs 作为主接口；
   - 将 marginal logits 明确标注为诊断用途；
   - 避免调用方误把 marginal 输出当作训练目标。
3. 评估 `head_entity` 是否仍被实际使用：
   - 若无实际用途，移除；
   - 若仅用于渲染提示，则将其职责与命名调整为更符合当前设计的形式。
4. 检查 `predict()` / `predict_batch()` 与训练目标的一致性，必要时补充基于 joint distribution 的辅助接口。
5. 清理 `get_num_scopes()` 与 `get_num_scope_classes()` 等重复接口，统一保留一套语义清晰的 API。

### 阶段四：补齐训练/验证最低闭环
1. 搜索项目中现有训练脚本、loss 实现或模型训练基建。
2. 若已有训练基建：
   - 将 encoder/planner 接入当前训练入口；
   - 保证最小前向训练流程可运行。
3. 若暂无完整训练基建：
   - 至少补充一个最小可运行的前向/损失计算测试链路；
   - 明确区分“已实现可训练前向链路”和“完整 teacher/DPO 训练尚未落地”的边界。
4. 增加对 deterministic hash、非零输入编码、planner joint 输出、agent 集成推理的测试。

### 阶段五：验证与回归检查
1. 运行与本项目匹配的测试命令，修复失败项。
2. 运行 lint。
3. 运行 typecheck。
4. 必要时增加一次端到端 smoke test，验证 agent 不再输出基于零输入的固定视图行为。

## 预期交付结果

1. `MemCompilerAgent` 不再使用零向量作为 obs/goal 输入。
2. encoder 输入链路具备真实、稳定、确定性的 observation/goal 特征。
3. `extract_global_stats()` 跨进程可复现。
4. planner 的主训练/推理接口与诊断接口边界清晰。
5. 至少具备一个可运行的最小前向验证闭环。
6. 测试、lint、typecheck 通过。

## 执行顺序建议

按以下顺序落地：
1. 先搜索并复用现有文本编码能力。
2. 立即修复 agent 零输入问题。
3. 随后修复确定性哈希与统计特征。
4. 再清理 planner 接口与冗余头。
5. 最后补充测试并执行验证命令。

## 风险与注意事项

1. 若项目中不存在任何现成文本编码器，需要设计一个工程上足够轻量的替代方案，避免引入新的大型依赖。
2. 若训练代码尚未存在，则本次实现应优先确保“推理链路正确 + 最小可训练前向存在”，不要在一次改动中盲目扩张到完整 teacher/DPO 流程。
3. 任何统计特征扩展都必须与已有数据结构兼容，不能破坏 event stream 与 compiler 的现有接口。
4. 若删除或修改 planner 旧接口，需要同步修复所有调用点与测试。
