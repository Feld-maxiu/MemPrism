# 对上个 encoder 方案的客观评价与最终实现方案（最终修订版）

## 先回应你的问题：为什么上个文档看起来“还是没修改”

原因不是我没读到你的反馈，而是我前一轮只在计划层面补充了分析，没有把“`window_size=16` 在 `max_steps=50` 任务里偏大，应进入最终实现方案”这件事明确写成**最终落地决策**。这导致文档虽然更新了部分分析，但从你的视角看，核心方案没有真正改到位。

这次我明确把它提升为最终方案的一部分：

1. **mean pooling → CLS pooling**
2. **EventWindowSummarizer 的默认 `window_size`：16 → 8**
3. **旧 checkpoint 兼容加载**
4. **增加 stickiness 诊断验证**

也就是说，你指出的问题是成立的：之前的文档修改不够彻底。下面是修订后的完整结论。

---

## Summary

用户给出的上个方案核心主张是：
1. 当前 planner 输出的视图类型存在明显的时间连续性 / 惯性；
2. 原因在于 [encoder.py](file:///home/Administrator/memcompiler/agent_system/view_planner/encoder.py#L400-L405) 中将四个 token (`obs`, `goal`, `window_summary`, `global_stats`) 经过 Transformer 后做了 **等权 mean pooling**；
3. 建议改为 **可学习 CLS token** 聚合，以减少“稳定特征主导 + 连续输出自强化”的问题。

经代码探索，我认为：
- 这个判断**方向正确**；
- 但它**只解释了问题的一部分**，不是全部；
- 除 mean pooling 外，`window_summary` 的窗口长度默认 `16`，在 ALFWorld 常见 `max_steps=50` 的设定下占整条轨迹的 32%，也会显著增强连续性；
- 最终实现不应只做“mean → CLS”这一个点修改，而应该采用一个**更稳妥、可回退、可诊断**的组合方案。

我的最终建议是：
1. **保留四 token 结构**（不引入更大序列或历史 view token）；
2. **将 encoder 聚合从 mean pooling 改为 CLS pooling**；
3. **同时将 EventWindowSummarizer 的默认 `window_size` 从 16 下调到 8**，使局部动态更敏感；
4. **增加一个轻量诊断出口**，用于量化 obs/goal/window/stats 的相对影响；
5. **暂不把 previous view action 显式喂回 encoder**，避免把“惯性”做成结构性依赖；
6. **在训练与评测阶段增加对比实验**，确认 CLS + smaller window 是否确实降低 view-type stickiness，而不是仅改变输出分布。

---

## Phase 1 Exploration / Current State Analysis

### 1. 当前 encoder 的实际结构
关键代码在 [encoder.py](file:///home/Administrator/memcompiler/agent_system/view_planner/encoder.py#L334-L405)

当前 `ViewEncoder.forward()` 的流程是：
1. 把四类输入各投影到 `d_model`：
   - `obs_embed`
   - `goal_embed`
   - `window_summary`
   - `global_stats`
2. 拼成长度为 4 的 token 序列：
   `seq = [o, g, w, s]`
3. 加位置编码
4. 过 4 层 TransformerEncoder
5. 对 4 个 token 的输出做 `encoded.mean(dim=1)`
6. 再过 `output_proj + LayerNorm`

这说明当前 encoder 的最终表征 `z_t`，确实是**四个 token 的等权平均**。

### 2. 当前 planner 的结构
关键代码在 [planner.py](file:///home/Administrator/memcompiler/agent_system/view_planner/planner.py#L61-L155)

planner 本身：
- 不直接看到 `obs/goal/window/stats` 四路输入；
- 它只消费 encoder 输出的单个 `z_t`；
- 然后用 joint 144-way action head 输出联合动作分布。

因此如果 `z_t` 本身“更新太慢”或“被稳定特征压平”，planner 会自然表现出较强的输出惯性。

### 3. 当前 inference 流程中并没有把 previous view action 喂回模型
关键代码在 [memcompiler_agent.py](file:///home/Administrator/memcompiler/agent_system/memcompiler_agent.py#L161-L180)

目前推理时 encoder 只看：
- 当前 `observation`
- 当前 `task_goal`
- 当前 `window_summary`
- 当前 `global_stats`

虽然 agent state 中确实记录了 `last_view_action`（见 [memcompiler_agent.py](file:///home/Administrator/memcompiler/agent_system/memcompiler_agent.py#L68-L72) 和 [memcompiler_agent.py](file:///home/Administrator/memcompiler/agent_system/memcompiler_agent.py#L140-L141)），但它**没有进入 encoder / planner 输入**。

所以“前面哪个视图类型输出得多，后面就更容易继续输出哪个”并不是因为代码显式把前一个 view type 喂回去了，而是**隐式地来自输入特征的时间平滑性 + 训练分布的连续性**。

### 4. window_summary/global_stats 本身就高度平滑
关键代码在 [encoder.py](file:///home/Administrator/memcompiler/agent_system/view_planner/encoder.py#L131-L190) 和 [encoder.py](file:///home/Administrator/memcompiler/agent_system/view_planner/encoder.py#L193-L331)

#### global_stats
- 统计窗口默认为 64 步；
- 特征如 `failure_ratio`、`state_change_ratio`、`recent_exception_streak`、`recent_no_change_streak` 等变化通常较慢；
- `recent_entity_hash` 虽会变化，但只是 1 维 hash，表达能力弱。

#### window_summary
- 默认窗口是 `16`（见 [encoder.py](file:///home/Administrator/memcompiler/agent_system/view_planner/encoder.py#L194-L196)）
- 大量是动作频率、结果频率、最大 streak、recency weighted count、transition count 这类统计量；
- 连续相邻步骤之间，这些特征通常只会发生小幅平滑变化。

#### 在 ALFWorld 中的相对尺度
- 当前评测脚本的默认 `max_steps=50`（见 [evaluate_memcompiler_planner_alfworld.py](file:///home/Administrator/memcompiler/scripts/evaluate_memcompiler_planner_alfworld.py#L85-L85)）
- 这意味着 `window_size=16` 占整条轨迹上限的 **32%**

这个比例偏大。它的后果是：
- `window_summary` 不是“最近局部状态”的摘要，而更接近“最近三分之一轨迹模式”的低通滤波；
- 连续两个 state 的 `window_summary` 重叠度很高；
- 与 `goal`、`global_stats` 一起，会进一步放大 encoder 的时间连续性。

因此，对用户提出的疑问“16 会不会大了点”，我的判断是：
> **会，大概率偏大。**
> 在 `max_steps≈50` 的任务里，`window_size=8` 会更合理；若要更强局部敏感性，甚至可以考虑 `4` 做对比实验。

### 5. 训练目标也会强化“连续输出”
关键代码在 [train_memcompiler_view_planner.py](file:///home/Administrator/memcompiler/scripts/train_memcompiler_view_planner.py#L415-L482)

无论 D1 还是 D2：
- 监督目标都作用在 joint action 上；
- 没有额外的 anti-stickiness regularization；
- 没有鼓励 step-to-step 重新评估 view type 的机制；
- 也没有对 token 重要性做显式监督。

因此如果 teacher / pair 数据在相邻状态上本来就常给出同类 view type，模型就会很自然地学到一个“低变化、低风险”的策略。

---

## 客观评价：上个方案说对了什么，没说全什么

### 上个方案说对的部分
1. **mean pooling 确实是一个合理嫌疑点**
   - 四 token 等权平均会削弱局部突变 token（尤其是 obs token）的影响；
   - 在 `goal/window/stats` 稳定、`obs` 变化的情况下，`obs` 的变化容易被平均掉。

2. **这会导致 z_t 的时间平滑性过强**
   - 相邻 state 的 `z_t` 差异可能比我们想要的小；
   - planner 在 joint logits 上就更容易延续上一类偏好。

3. **CLS pooling 是一个合理替代**
   - 它允许模型学习非均匀聚合；
   - 可以让 encoder 自己学“这一步到底该更看 obs 还是更看 summary/stats”。

### 上个方案没说全的部分
1. **惯性不只是 pooling 的问题**
   - 更深层的原因是 `window_summary/global_stats/goal` 本身就平滑；
   - 尤其是 `window_size=16` 在 `max_steps=50` 的任务里偏大；
   - 数据分布中相邻 step 的 label 也可能天然连续；
   - 因此就算换成 CLS，惯性也未必完全消失，只会缓解。

2. **不能简单推断“75% 输入不变，所以输出惯性必然大”**
   - Transformer 并不是线性平均器；
   - 即使只改一个 token，如果注意力学得好，也可能足以改写输出；
   - 真正的问题是：当前架构里没有显式机制保证 obs token 能主导关键变化。

3. **直接加 previous view token 不是好主意**
   - 这会把隐式惯性变成显式先验；
   - 会进一步放大“上一类视图继续输出”的 tendency；
   - 与用户现在想解决的问题方向相反。

4. **只改 architecture 不做诊断，后续很难知道是否真的解决了问题**
   - 需要配套验证：输出变化率、连续 block 长度、view-type entropy、对 obs perturbation 的敏感性。

结论：
> 上个方案是一个**不错的一阶诊断和局部修复建议**，但如果作为“最终方案”还不够完整。最终实现应采用“CLS pooling + 缩小 window_size + 诊断验证”，而不是单独把 mean 换掉就结束。

---

## Final Recommended Implementation

### 方案总览
最终建议实现为：

#### A. 架构改动（必须做）
在 [encoder.py](file:///home/Administrator/memcompiler/agent_system/view_planner/encoder.py)
- 为 `ViewEncoder` 增加一个 learnable `cls_token`
- 将 token 序列从 `[o, g, w, s]` 改为 `[cls, o, g, w, s]`
- Transformer 输出后，改为 `encoded[:, 0, :]` 作为 `z_t`
- 删除 `mean(dim=1)` 聚合

#### B. 窗口改动（建议一起做）
- 将 `EventWindowSummarizer` 的默认 `window_size` 从 `16` 改为 `8`
- 将主要调用点一并同步：
  - [evaluate_memcompiler_planner_alfworld.py](file:///home/Administrator/memcompiler/scripts/evaluate_memcompiler_planner_alfworld.py#L406-L406)
  - 测试文件中显式构造 `EventWindowSummarizer(window_size=16, ...)` 的地方

#### C. 保持兼容（必须做）
在 checkpoint load 路径上保证：
- 旧 checkpoint 不含 `cls_token` 时仍可加载；
- 新增参数随机初始化即可；
- 这意味着相关 `load_state_dict(..., strict=True)` 路径需要兼容新增参数。

#### D. 诊断输出（建议做）
在 [train_memcompiler_view_planner.py](file:///home/Administrator/memcompiler/scripts/train_memcompiler_view_planner.py) 或独立诊断脚本中增加：
- 相邻 step 的 predicted tau 连续长度统计
- predicted tau 分布 entropy
- obs perturbation / goal perturbation 下的 tau 变化率
- 同一 `window_summary/global_stats` 下替换 `obs_embed` 的输出变化率
- 对比 `window_size=16` 与 `window_size=8` 的 stickiness 差异

#### E. 暂不做的事（明确不做）
- 不把 `last_view_action` 喂入 encoder
- 不引入更长的 history token 序列
- 不同时重构 global_stats 设计
- 不对 planner head 做额外 temporal smoothing / anti-smoothing 正则

这样实现最小、直接、可解释，而且不会引入与当前问题方向相反的新偏置。

---

## 具体文件级改动方案

### 1. [encoder.py](file:///home/Administrator/memcompiler/agent_system/view_planner/encoder.py)

#### 修改内容
在 `ViewEncoder.__init__`：
- 新增 `self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))`
- 用适当初始化（如 `nn.init.normal_(..., std=0.02)`）

在 `forward()`：
- 计算 batch size
- `cls = self.cls_token.expand(batch_size, -1, -1)`
- `seq = torch.cat([cls, o, g, w, s], dim=1)`
- `encoded = self.transformer(seq)`
- `z = encoded[:, 0, :]`
- 后续 `output_proj` 和 `norm` 保持不变

在 `EventWindowSummarizer.__init__`：
- 默认参数 `window_size: int = 16` 改为 `8`

#### 为什么这样改
- 最小化结构改动；
- 不改变下游 planner 接口；
- 只替换聚合器；
- 同时缩短局部统计窗口，减少 summary 对连续 state 的过强平滑；
- 允许 encoder 学习“哪一路输入应主导当前 step”。

### 2. [train_memcompiler_view_planner.py](file:///home/Administrator/memcompiler/scripts/train_memcompiler_view_planner.py)

#### 修改内容
不需要改训练逻辑本身，但需要确认：
- 从旧 checkpoint 恢复时新增的 `cls_token` 不会报错；
- 若现有加载路径是 `strict=True`，需要改成兼容新增参数的方式。

#### 重点检查点
- [load_checkpoint](file:///home/Administrator/memcompiler/scripts/train_memcompiler_view_planner.py#L731-L741)
  当前在 `model_state_dict` 路径使用 `strict=True`。

这意味着如果直接拿旧 checkpoint 加载到新 encoder，**这里会报错**，因为新增了 `cls_token`。

所以最终实现必须：
- 对 `model_state_dict` 路径支持兼容新增参数加载；
- 缺失的 `cls_token` 保留随机初始化。

### 3. [evaluate_memcompiler_planner_alfworld.py](file:///home/Administrator/memcompiler/scripts/evaluate_memcompiler_planner_alfworld.py)

#### 修改内容
把：
- `EventWindowSummarizer(window_size=16, output_dim=128)`
改成：
- `EventWindowSummarizer(window_size=8, output_dim=128)`

原因：评测时如果仍沿用 16，会与训练诊断不一致。

### 4. 测试文件
至少同步检查：
- [test_view_planner.py](file:///home/Administrator/memcompiler/tests/test_view_planner.py#L205-L205)
- [test_view_planner.py](file:///home/Administrator/memcompiler/tests/test_view_planner.py#L213-L213)
- [test_memcompiler_integration.py](file:///home/Administrator/memcompiler/tests/test_memcompiler_integration.py#L242-L242)

如果这些测试是“只验证 shape/非零”，则可以直接改成 `8`；
如果是为了固定老行为，需要明确更新预期。

### 5. [memcompiler_agent.py](file:///home/Administrator/memcompiler/agent_system/memcompiler_agent.py)

#### 结论
无需修改推理逻辑。

原因：
- agent 当前只调用 `self.encoder(...)`；
- encoder 输出形状不变；
- planner 接口不变。

### 6. 诊断脚本 / 现有诊断逻辑
建议复用 [diagnose_memcompiler_view_distill.py](file:///home/Administrator/memcompiler/scripts/diagnose_memcompiler_view_distill.py)
并增加一个新诊断模式或轻量脚本，用于比较：
- mean pooling checkpoint
- cls pooling checkpoint
- `window_size=16` checkpoint
- `window_size=8` checkpoint

指标：
- `selected_tau` 分布
- 连续相同步数 block 分布
- obs 替换时的 tau 变化率
- 相邻 step 的 tau 转移矩阵熵

---

## Assumptions & Decisions

1. **假设用户的“前面哪个视图类型输出得多，后面就更依赖哪个”主要指 inference 时的连续 block 现象**，不是说代码里显式读了 previous view type。
2. **决定不把 previous view action 作为输入特征引入**，因为这会放大而不是削弱惯性。
3. **决定采用 CLS pooling 作为最终实现**，因为它是对当前四-token encoder 的最小侵入式改法。
4. **决定把 checkpoint 兼容加载纳入实现范围**，否则旧模型无法继续用。
5. **决定同时把 `window_size` 从 16 调到 8**，因为在 `max_steps≈50` 的任务里 16 偏大。
6. **决定配套增加诊断验证**，否则无法客观证明问题确实缓解。

---

## Verification Steps

实现完成后，应至少做以下验证：

### 1. 静态/单元验证
- 新 encoder 前向是否输出 `(B, d_model)`
- 旧 checkpoint 是否能成功加载到新 encoder（缺失 `cls_token` 不报错）
- 推理路径 [memcompiler_agent.py](file:///home/Administrator/memcompiler/agent_system/memcompiler_agent.py#L161-L180) 无接口变化
- `window_size=8` 后测试仍通过

### 2. 分布验证
对同一验证集比较新旧模型：
- `selected_tau` 分布
- `selected_sigma` 分布
- `selected_gamma` 分布
- 连续相同 tau 的平均 block 长度

### 3. 敏感性验证
固定 `window_summary/global_stats`，替换 `obs_embed`：
- 统计 tau 变化率是否提升
- 统计 joint action top-1 变化率是否提升

再比较 `window_size=16` vs `window_size=8`：
- tau 连续 block 长度是否下降
- 对最近局部变化的响应是否更快

### 4. 回归验证
确认：
- D1/D2 训练脚本仍可运行
- 评测脚本仍可加载 checkpoint
- planner 不会出现新的 shape / state_dict 错误

---

## Final Recommendation

对“上个方案”的最终评价：

> **合理，但不完整。**
> 它正确抓住了 mean pooling 这个关键点；
> 但忽略了 `window_size=16` 在 50-step 任务里偏大的问题。

最终应实现为：

1. **mean pooling → CLS pooling**
2. **window_size: 16 → 8**
3. **兼容旧 checkpoint 加载**
4. **增加 stickiness 诊断验证**
5. **不引入 previous view action 作为输入**

如果后续 CLS+window=8 改完后，stickiness 仍明显存在，再考虑第二层方案：
- 弱化 `window_summary/global_stats` 权重
- 或给 obs token 增加更强的 gating / residual path

但那应作为下一阶段，不应与本次改动一起混做。