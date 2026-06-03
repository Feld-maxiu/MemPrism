# ActionOutcome 中 state change 与其它视图一致化的实现计划

## 目标
让 ActionOutcome 视图中的 state change 显示逻辑与其它状态类视图保持一致：当某个 effect 的 `new_value` 与该 key 上一次已观察到的 `new_value` 相同时，不再显示为新的 state change，而是显示为 `no observed change`。

## 现状分析
1. ActionOutcome 当前在提取阶段直接把事件的 `delta_s` 转成 `effects`，每个 attempt 原样保留 `old_value/new_value`，没有按 key 回看历史值。
2. 渲染阶段的 `ActionEffectRenderer._effect_text()` 只做文本格式化：
   - 有 `new_value` 时显示 `path -> new_value`
   - 否则有 `old_value` 时显示 `path was old_value`
   - 否则显示 `path`
3. `ActionEffectRenderer._attempt_text()` 只依据 `outcome_label(...)` 和 `effects` 决定展示：
   - exception -> `exception`
   - no_observed_change / unproductive_repeat -> `no_observed_change`
   - 否则统一走 `state_change: ...`
4. 其它状态视图（尤其 EntityState）虽然没有显式输出 `no observed change` 文案，但它们本质上是按 key 累积状态序列来展示的；ActionOutcome 当前缺少这一步“与上一次同 key 的值比较”的归一化，因此同值重复仍会被当成新变化展示。

## 实现步骤
1. 在 `agent_system/view_compiler/extractors/action_outcome.py` 中，为每个 effect key/path 维护“上一次已观察到的 new_value”。
2. 遍历事件的 `delta_s` 时，对每个 effect 增加一致性判定字段，例如：
   - `observed_change`: 当前 `new_value` 是否相对该 key 的上次 `new_value` 发生变化
   - `previous_new_value`: 该 key 上一次已观察到的 `new_value`
3. 判定规则：
   - 若当前 `new_value` 为空，保持现有逻辑，不强行改成 `no observed change`
   - 若当前 `new_value` 与该 key 的上一次 `new_value` 相同，则该 effect 标记为“无新观察变化”
   - 若不同，则视为真实 state change，并更新该 key 的最近值
4. 在 attempt 级别增加聚合判断：
   - 如果一个 attempt 的所有可比较 effects 都是重复值，且不存在 exception，则将该 attempt 的展示结果转为 `no_observed_change`
   - 如果部分 effect 有变化、部分没有变化，则仍保留 `state_change`，但只展示真正变化的 effects，或明确保留重复标记供渲染层决定
5. 在 `agent_system/view_compiler/renderers/action_outcome_renderer.py` 中调整展示逻辑：
   - 当 attempt 被标为重复观察时，输出 `no_observed_change`
   - 当 attempt 仍是 `state_change` 时，只渲染 `observed_change=True` 的 effect 文本，避免把重复值继续画成 `path -> same_value`
6. 检查合并逻辑 `_merge_consecutive_attempts()`：
   - 复用现有 `no_observed_change` 合并策略
   - 确保新判定出的重复 attempt 能自然并入连续 no_observed_change 分组
7. 验证要点：
   - 同一 key 首次出现时仍显示 state change
   - 后续同 key 且 same `new_value` 时显示 no observed change
   - 若同一 attempt 中多个 key，只有部分重复，不应错误整体降级为 no observed change
   - exception 仍优先显示 exception
   - move / take 这类会产生多个 delta 的动作不会被误伤

## 预期改动文件
- `agent_system/view_compiler/extractors/action_outcome.py`
- `agent_system/view_compiler/renderers/action_outcome_renderer.py`

## 风险点
1. `key` 与 `path` 的归一化要保持稳定，否则同一语义状态可能无法命中“上一次值”。
2. 多 effect 的 attempt 需要谨慎处理“部分变化、部分重复”的情况，避免过度简化。
3. 如果上游 annotator 给出的 key 粒度不稳定，仍可能影响重复检测效果，但这属于数据质量问题，不是渲染层逻辑问题。

## 建议实现原则
- 尽量把“是否与上次一致”的判定放在 extractor，而不是 renderer。
- renderer 只负责展示 extractor 归一化后的语义结果，这样更符合当前 view compiler 的分层。
