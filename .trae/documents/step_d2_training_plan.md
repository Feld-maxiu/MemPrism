# 基于 d1_epoch_30.pt 的 Step D2 训练脚本规划

## 目标

严格按照 [MemCompiler_V3.md](file:///home/Administrator/memcompiler/MemCompiler_V3.md) 中的 Step C / Step D2 定义，实现一个 **ALFWorld 专用的 Step D2 训练流程**，以
[d1_epoch_30.pt](file:///home/Administrator/memcompiler/checkpoints/planner_alfworld_minilm_v2_d1_soft1_cosine50/d1_epoch_30.pt)
作为初始化 checkpoint / reference policy 来源，并使用
`/home/Administrator/models/Qwen2.5-VL-7B-Instruct`
作为 **AMR 推理模型**。

本次实现目标不是泛化框架，而是先把你当前 ALFWorld 路线打通：

1. 基于已有预处理特征与 reference trajectory 构造 Step C 候选；
2. 对每个候选渲染视图并调用 Qwen2.5-VL-7B-Instruct 做单步动作预测；
3. **由模型抽取 action_type 与 entities（实体集合）**，并按文档中的新 AMR 规则打分；
4. 构造 Step D2 的 DPO pairs；
5. 基于这些 pairs 从 D1 checkpoint 继续训练，产出 D2 checkpoint。

---

## 这次修订后的 AMR 核心理解

这里的 AMR 规则中：
- `type` = 动作类型
- `args` = **实体集合**，不是通用参数槽位

因此 AMR 五级打分应理解为：

1. **type 匹配，实体集合全匹配** → 1.00
2. **type 匹配，实体集合部分匹配** → 0.75
3. **type 匹配，实体集合不匹配** → 0.50
4. **type 不匹配，但实体集合有重叠** → 0.25
5. **type 不匹配，实体集合也无重叠** → 0.00

这里“部分匹配”的前提就是：
- 一个动作可能涉及多个实体
- 因此 reference / predicted 的实体集合可能：
  - 完全相同
  - 部分交集
  - 完全不相交

所以这次实现里，模型负责抽取：
- `action_type`
- `entities: List[str]`

程序侧负责：
- 判断 type 是否一致
- 判断实体集合是全匹配 / 部分重叠 / 无重叠
- 输出最终 AMR 分数

---

## 整体实施思路

为了让实现职责清晰、便于调试，计划拆成两个脚本：

### 脚本 A：构造 Step D2 pairs
新增：
- `/home/Administrator/memcompiler/scripts/build_step_d2_pairs_alfworld.py`

职责：
- 读取预处理特征与参考轨迹
- 重建每个 decision state
- 生成 Step C 候选视图动作
- 渲染候选视图
- 调用 Qwen2.5-VL-7B-Instruct 进行单步动作预测
- 调用模型抽取 `reference action` 与 `predicted action` 的 `action_type + entities`
- 计算新 AMR
- 按新规则构造 DPO pairs
- 保存训练数据和审计日志

### 脚本 B：执行 D2 训练
新增：
- `/home/Administrator/memcompiler/scripts/train_step_d2_from_pairs.py`

职责：
- 读取脚本 A 生成的 DPO pair 数据
- 从 `d1_epoch_30.pt` 初始化 theta policy
- 从同一 checkpoint 冻结 reference policy
- 执行 DPO 训练
- 保存 `d2_epoch_*.pt` 与 `final.pt`

这样拆分的优点是：
- Step C / AMR 构造更容易调试
- DPO 训练逻辑可以高度复用现有代码
- 如果后续要换 AMR 模型，只需要重跑脚本 A

---

## 已有代码的复用点

### 1. 模型与 DPO 训练主循环
直接复用 [train_memcompiler_view_planner.py](file:///home/Administrator/memcompiler/scripts/train_memcompiler_view_planner.py) 中：
- `ViewPolicyModel`
- `DPORecordDataset`
- `dpo_loss`
- `train_d2_epoch`
- `evaluate_d2`
- `save_checkpoint` / `load_checkpoint`

结论：**训练部分不需要从零写**，重点是补齐高质量 D2 pair 数据构造。

### 2. 视图渲染与 Planner 推断
可复用 [evaluate_memcompiler_planner_alfworld.py](file:///home/Administrator/memcompiler/scripts/evaluate_memcompiler_planner_alfworld.py) 中：
- `load_policy_model`
- `render_planner_view`
- `build_view_prompt`
- planner checkpoint 配置读取逻辑

### 3. VLM 调用与动作解析
可复用 [evaluate_optical_view_vs_text_alfworld.py](file:///home/Administrator/memcompiler/scripts/evaluate_optical_view_vs_text_alfworld.py) 中：
- `VLMModelClient`
- `encode_image_base64`
- `parse_prediction`

### 4. 参考轨迹与特征对齐
可复用 [preprocess_training_data.py](file:///home/Administrator/memcompiler/scripts/preprocess_training_data.py) 中的对齐方式：
- `(trajectory_id, step_idx) -> record`
- `(trajectory_id, step_idx) -> raw trajectory step`

---

## 关键设计一：Step C 候选集合

对每个 `(trajectory_id, step_idx)` 的 decision state，构造 $K=12$ 个候选，遵循文档：

1. teacher top-3
2. 当前 distill planner top-3
3. 围绕 anchor action 的三类 axis perturbation：
   - 改 `tau`
   - 改 `sigma`
   - 改 `gamma`
4. 三个分层随机动作
5. 去重后不足 12，再从 144 动作空间分层补齐

### anchor action 选择
优先级：
1. `teacher_top_actions[0]`
2. planner top-1
3. 若还缺失，则使用固定默认 action（仅作保底）

### 每个候选要保存的字段
- `view_action`
- `source`（teacher / planner / perturb_tau / perturb_sigma / perturb_gamma / random）
- `candidate_rank`
- `render_cost`
- `model_output`
- `predicted_action_raw`
- `predicted_action_canonical`
- `reference_action_canonical`
- `amr`
- `amr_reason`

---

## 关键设计二：AMR 中的 action_type 与 entities 改为模型抽取

### 不采用的方案
不再把 AMR 的 `action_type` / `entities` 主要交给规则或词法模板抽取。

### 采用的方案
**把 reference action 和 predicted action 的语义结构抽取交给模型完成**。

AMR 不直接比较两段字符串，而是比较模型抽取出的：
- `action_type`
- `entities`

### 拟实现方式
新增一个独立的“动作语义抽取”提示模板，输入：
- 当前 ALFWorld goal
- 当前 observation
- admissible commands
- reference action 文本
- predicted action 文本

输出一个结构化 JSON，例如：

```json
{
  "reference": {
    "action_type": "go",
    "entities": ["drawer 1"]
  },
  "predicted": {
    "action_type": "go",
    "entities": ["drawer 1"]
  }
}
```

如果一个动作涉及多个实体，则输出：

```json
{
  "reference": {
    "action_type": "put",
    "entities": ["mug", "cabinet"]
  },
  "predicted": {
    "action_type": "put",
    "entities": ["mug", "drawer"]
  }
}
```

然后程序侧只负责：
1. 校验 JSON 是否合规；
2. 取出 `action_type` 与 `entities`；
3. 比较实体集合关系；
4. 按文档规则打 AMR 分数。

### 为什么这样更合理
因为 ALFWorld 动作的实体并不总是固定出现在某个参数位里，而是可能自然地散落在动作短语中。把实体集合交给模型抽取，比规则切词更贴近你要的语义 AMR。

### 实现细节
优先采用二段式稳定方案：
- 第 1 次：模型根据 view 预测动作
- 第 2 次：模型对 `reference action` 与 `predicted action` 输出 `action_type + entities`

后续若稳定，再考虑合并成一次调用。

---

## 关键设计三：实体集合比较逻辑

模型抽取出：
- `reference.action_type`
- `reference.entities`
- `predicted.action_type`
- `predicted.entities`

之后程序做如下判断。

### 1. type match
```text
reference.action_type == predicted.action_type
```

### 2. entities 全匹配
当且仅当：
- 两边实体集合完全相同
- 且都非空

### 3. entities 部分匹配
当且仅当：
- 两边实体集合有交集
- 但不完全相同

### 4. entities 不匹配
当且仅当：
- 两边实体集合无交集

### 5. 最终 AMR
- type match + full entity match → 1.00
- type match + partial entity overlap → 0.75
- type match + no entity overlap → 0.50
- type mismatch + entity overlap → 0.25
- type mismatch + no entity overlap → 0.00

### 保存解释字段
每个候选记录中保存：
- `type_match`
- `reference_entities`
- `predicted_entities`
- `entity_overlap`
- `entity_match_mode`（full / partial / none）
- `amr_reason`

这样后续可以清晰检查每个 0.75 / 0.25 是怎么来的。

---

## 关键设计四：cost 只在合法条件下参与偏好

按照文档修订版，偏好规则改成：

- 先按 AMR 比较
- 仅当 `AMR(a+) = AMR(a-) >= 0.25` 时，才允许 cost 决定偏好
- 低 AMR 候选即使更便宜，也不能成为 preferred

### 因此 pair 构造规则为
对每个状态：

#### 1. positive 选择
- 先取最高 AMR 候选
- 若并列且该并列分数 `>= 0.25`，选 cost 更低者

#### 2. hard negative 选择
优先从这些来源中选：
- teacher
- planner
- axis perturbation

但必须满足：
- 它不是 positive
- 它在偏好排序上劣于 positive
- 且满足 margin 条件

#### 3. random negative 选择
来自 random candidates，满足同样的偏好约束与 margin 约束。

### 关于 margin 的处理
文档中写：

$$
S(a^+) - S(a^-) \ge m
$$

这里的实现计划是：
1. 先通过 AMR 规则判断谁是合法 positive / negative
2. 只有在这个合法偏好关系已经成立后，才去看 `S` 的 margin 是否够大

这样就不会出现“低 AMR 但超便宜”的候选靠 cost 扭转偏好。

---

## 输出产物设计

### 1. 训练用 `.pt`
每条记录包含：
- `obs_embed`
- `goal_embed`
- `window_summary`
- `global_stats`
- `trajectory_id`
- `step_idx`
- `a_plus`
- `a_minus`
- `pair_type`
- `metadata`

`metadata` 里保存：
- `amr_plus`
- `amr_minus`
- `cost_plus`
- `cost_minus`
- `score_plus`
- `score_minus`
- `source_plus`
- `source_minus`
- `reference_action_text`
- `predicted_action_plus`
- `predicted_action_minus`
- `reference_action_type`
- `predicted_action_type_plus`
- `predicted_action_type_minus`
- `reference_entities`
- `predicted_entities_plus`
- `predicted_entities_minus`
- `entity_match_mode_plus`
- `entity_match_mode_minus`
- `amr_reason_plus`
- `amr_reason_minus`

### 2. 审计日志 `.jsonl`
每个 decision state 一行，记录：
- 候选全集
- 每个候选的来源、view action、AMR、cost、预测动作、抽取出的 action_type / entities
- 最终 positive / negative
- 如果跳过，说明原因

### 3. 汇总统计 `.json`
包括：
- 总 decision states
- 成功生成 pair 的 states 数量
- hard negative pair 数量
- random negative pair 数量
- AMR 分布
- 不同候选来源成为 positive 的占比
- 因模型抽取失败 / JSON 失败而跳过的比例

---

## D2 训练脚本设计

新增：`train_step_d2_from_pairs.py`

### 参数
- `--dpo-data`
- `--init-checkpoint`
- `--output-dir`
- `--epochs`
- `--batch-size`
- `--lr`
- `--beta`
- `--alpha`
- `--val-ratio`
- `--lr-schedule cosine`
- `--amp bf16`

### 训练逻辑
- `theta_model` 从 `d1_epoch_30.pt` 加载
- `ref_model` 从同一 checkpoint 加载并冻结
- 只训练 theta
- 复用现有 `dpo_loss` / `train_d2_epoch` / `evaluate_d2`

### 保存
- `d2_epoch_{k}.pt`
- `final.pt`
- `metrics.jsonl`

---

## 分阶段实施顺序

### 第一阶段：实现 Step D2 pair 构造脚本
1. 对齐预处理特征与 reference trajectory
2. 重建 decision state / event stream
3. 加载 D1 planner checkpoint
4. 构造 12 个候选 view actions
5. 渲染视图
6. 调 Qwen2.5-VL-7B-Instruct 做动作预测
7. 调模型做 reference/predicted 的 `action_type + entities` 抽取
8. 计算新 AMR
9. 构造 DPO pairs
10. 落盘保存

### 第二阶段：实现 D2-only 训练脚本
1. 读取 DPO pairs
2. 初始化 theta/ref
3. 执行 DPO 训练
4. 保存 checkpoint

### 第三阶段：小规模验证
先在少量样本上验证：
- Qwen2.5-VL-7B-Instruct 接口是否稳定
- `action_type + entities` 抽取 JSON 是否稳定
- AMR 分布是否合理
- 生成的 pair 数量是否足够

之后再全量跑。

---

## 关键风险点

### 风险 1：reference trajectory 是否包含 admissible_commands
如果不包含，就会影响 Step C 的单步验证真实性。

处理策略：
- 实现前先只读检查 reference policy 文件结构
- 若缺失，再决定是否从原环境重放获得 admissible actions

### 风险 2：模型抽取 action_type / entities 的 JSON 稳定性
因为你要求实体集合交给模型提取，这一步比纯规则方案更强，但也更依赖输出格式稳定。

处理策略：
- 抽取步骤单独封装
- 严格 JSON schema 校验
- 失败样本记录到日志
- 允许 `--skip-invalid-extractions`

### 风险 3：Step C 成本较高
每个状态有多次 VLM 调用，成本会显著高于普通离线预处理。

处理策略：
- 脚本必须支持 `--max-samples`
- 支持 `--start-index`
- 支持断点续跑
- 支持周期性 partial save

---

## 最终预期新增文件

预计新增：
- `/home/Administrator/memcompiler/scripts/build_step_d2_pairs_alfworld.py`
- `/home/Administrator/memcompiler/scripts/train_step_d2_from_pairs.py`

可能需要小幅复用或扩展：
- `/home/Administrator/memcompiler/agent_system/view_planner/training/reference_actions.py`
- `/home/Administrator/memcompiler/scripts/train_memcompiler_view_planner.py`

但原则上应尽量把新逻辑放在新脚本里，避免污染现有 D1 / 通用训练逻辑。

---

## 我建议的执行方式

等你确认这个计划后，我会按下面顺序开始实现：

1. 先写 `build_step_d2_pairs_alfworld.py`
2. 先在小样本上 smoke test
3. 你看 AMR / pair 日志是否合理
4. 再写 `train_step_d2_from_pairs.py`
5. 最后给你完整训练命令

这个顺序最稳，因为真正最容易出问题的是：
- 候选构造
- 模型化 `action_type + entities` 抽取
- AMR 打分

而不是 DPO 训练本身。