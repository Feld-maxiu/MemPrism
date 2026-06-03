# 计划：重构 MemCompiler\_V3.md 视图类型（5 → 4）+ 精简 Outcome Type

## 概述

修改 `MemCompiler_V3.md`，完成两项变更：

1. 将当前 5 个视图类型替换为 4 个新视图类型
2. 将 outcome\_type 精简为 3 类：`exception`、`state_update`、`no_observed_change`

核心数值变化：视图动作空间从 **180 (5×3×4×3)** 变为 **144 (4×3×4×3)**（outcome filter 仍为 4 值，不影响乘法因子）。

***

## 旧 → 新 映射关系

### 视图类型

| 旧视图类型         | 新视图类型                     | 核心区别                                                     |
| ------------- | ------------------------- | -------------------------------------------------------- |
| Timeline      | **TemporalTrace（时间轨迹视图）** | key=时间/步数，value=动作+outcome\_type+delta；"按时间看历史"          |
| ActionOutcome | **ActionEffect（动作效果矩阵）**  | key=动作类型+实体，value=尝试次数+每次outcome/delta；"按动作模式看历史"        |
| StateTable    | **EntityState（实体状态矩阵）**   | key=实体，value=key→new\_value 变化序列(无old\_value)；"按实体状态看历史" |
| CausalChain   | **DependencyChain（依赖链）**  | key=锚点事件，value=关联历史事件+链接类型；"从当前事件回溯关联历史"                 |
| Diff          | **删除**                    | delta 融入各视图 value，不再单独成类型                                |

### Outcome Type

| 旧             | 新                        | 含义                                                  |
| ------------- | ------------------------ | --------------------------------------------------- |
| SUCCESS       | _删除_                     | success 由任务实体精准匹配判定，不作为独立 outcome\_type             |
| FAILURE       | _删除_                     | 归入 `no_observed_change`(无delta) 或 `exception`(环境异常) |
| STATE\_CHANGE | **state\_update**        | 可观测的状态变化，有有效 delta                                  |
| NO\_CHANGE    | **no\_observed\_change** | 无有效 delta，也无明显信息增益                                  |
| EXCEPTION     | **exception**            | 仅限环境异常（如网页 error）                                   |
| UNKNOWN       | _删除_                     | 归入 `no_observed_change`                             |

### Outcome Filter（范围过滤器 c）

| 旧                                           | 新                                                        |
| ------------------------------------------- | -------------------------------------------------------- |
| `c ∈ {all, failure, state-change, success}` | `c ∈ {all, exception, state_update, no_observed_change}` |

***

## 各节详细修改

### 第 2.2 节：事件流形式化（第 57-75 行）

**修改 0a**：更新 outcome\_type 的描述（第 73 行）：

旧：

> $\textsf{outcome\_type}$ 给出成功、失败、无变化、异常等结果类型

新：

> $\textsf{outcome\_type}$ 归入三类互斥标签：$\textsf{exception}$ 仅限环境异常（如网页 error）；$\textsf{state\_update}$ 表示产生可观测的状态变化（有有效 delta）；$\textsf{no\_observed\_change}$ 表示无有效 delta 且无信息增益

### 第 2.3 节：视图动作空间（第 77-101 行）

**修改 1**：更新视图类型集合 `T`（第 90 行）：

```
旧：T = {Timeline, StateTable, ActionOutcome, CausalChain, Diff}
新：T = {TemporalTrace, ActionEffect, EntityState, DependencyChain}
```

**修改 2**：更新数量描述："五个类型"→"四个类型"，"五元集合"→"四元集合"（第 89 行）。

**修改 3**：更新结果过滤 c 的值（第 95 行）：

```
旧：c ∈ {all, failure, state-change, success}
新：c ∈ {all, exception, state_update, no_observed_change}
```

**修改 4**：更新动作空间大小：所有 `180` → `144`，`5 × 3 × 4 × 3 = 180` → `4 × 3 × 4 × 3 = 144`（第 101 行）。

**修改 5**：更新所有 "180 类" 引用（第 101 行）：

* `180 类 categorical policy` → `144 类 categorical policy`

* `|\mathcal{A}^{\text{view}}| = 5 \times 3 \times 4 \times 3 = 180` → `= 4 \times 3 \times 4 \times 3 = 144`

* "180 类联合分布" → "144 类联合分布"

### 第 2.4 节：视图类型的形式化与编译目标（第 103-155 行）

**修改 6**：重写表 1：

| 视图类型            | 主导关系                         | 典型子任务                      |
| --------------- | ---------------------------- | -------------------------- |
| TemporalTrace   | 时间—动作—outcome—delta 序列       | 循环检测、进度追踪、首次偏离定位           |
| ActionEffect    | (动作类型+实体)→尝试次数→outcome/delta | 失败归因、无效操作识别、重复检测           |
| EntityState     | 实体→属性变化序列                    | 状态追踪、目标比较、对象生命周期分析         |
| DependencyChain | 锚点事件→关联历史事件链                 | root cause 定位、失败传播分析、上下文回溯 |

**修改 7**：重写各视图类型形式化定义，示例中的 outcome 名称同步更新：

* **"Timeline 视图" → "TemporalTrace 视图"**（第 114-121 行）：

  * key=时间/步数，value=动作+outcome\_type+可选delta

  * 示例：`Step 1 | go sink | state_update | agent.location -> sink`

  * 示例：`Step 3 | put mug cab | no_observed_change | -`

* **"ActionOutcome 视图" → "ActionEffect 视图"**（第 130-138 行）：

  * key=action\_type+entity，value=attempt count+每次outcome/delta

  * 示例：

    ```
    clean + mug:
      attempt 1 -> state_update: mug.state -> clean
    put + mug:
      attempt 1 -> no_observed_change
      attempt 2 -> state_update: mug.location -> cabinet
    ```

* **"StateTable 视图" → "EntityState 视图"**（第 122-129 行）：

  * key=entity，value=key→new\_value 变化序列（无old\_value）

  * 示例：

    ```
    mug:
      location: table -> sink -> cabinet
      state: dirty -> clean
    agent:
      location: kitchen -> sink -> cabinet
      holding: - -> mug -> -
    ```

* **"CausalChain 视图" → "DependencyChain 视图"**（第 139-146 行）：

  * key=锚点事件，value=关联历史事件

  * 锚点事件类型：最新事件、最近 exception、最近 no\_observed\_change、最近涉及 task entity 的事件、最近重复动作/实体

  * 关联类型：`same_entity`、`state_update_context`、`prior_state_update`、`same_action_entity`

  * 表格示例（outcome 名称已更新）：

  | Anchor Step | Anchor Action      | Anchor Outcome       | Linked Step | Link Type              | Linked Event Summary                      |
  | ----------- | ------------------ | -------------------- | ----------- | ---------------------- | ----------------------------------------- |
  | Step 10     | put mug in cabinet | no\_observed\_change | Step 8      | same\_entity: mug      | take mug → agent.holding = mug            |
  | <br />      | <br />             | <br />               | Step 7      | state\_update\_context | go cabinet → agent.location = cabinet     |
  | <br />      | <br />             | <br />               | Step 5      | prior\_state\_update   | clean mug → mug.state = clean             |
  | <br />      | <br />             | <br />               | Step 3      | same\_action\_entity   | put mug in cabinet → no\_observed\_change |

* **删除 "Diff 视图"**（第 147-155 行）：整段删除。

**修改 8**：第 2.4 节结尾段落（第 155 行）：5 类 → 4 类，渲染器列表 `(Render_tl, ..., Render_df)` → `(Render_tt, Render_ae, Render_es, Render_dc)`。

### 第 2.5 节：光学视图编译器的实现（第 157-171 行）

**修改 9**：更新渲染描述（第 165-166 行）：

```
旧：Timeline 采用横向时序条带配合事件徽章,
    StateTable 采用带颜色编码的状态变化矩阵,
    ActionOutcome 采用左右分栏的动作—结果对齐卡片,
    CausalChain 采用自近因向远因的箭头链路图,
    Diff 采用以基线与当前为两列的变更高亮表

新：TemporalTrace 采用横向时序条带配合事件徽章,
    ActionEffect 采用按(动作类型+实体)分组的尝试次数卡片,
    EntityState 采用按实体聚类的属性变化序列表,
    DependencyChain 采用锚点事件—关联历史事件表
```

**修改 10**：更新数量引用：

* "五种光学形态" → "四种光学形态"

* "五类共享同一输入" → "四类共享同一输入"

* "五类视图各自对应一套光学布局模板" → "四类视图..."

### 第 2.6 节：视图规划器与训练（第 173-290 行）

**修改 11**：更新所有 `180` → `144`：

* `180 类联合分类器` → `144 类联合分类器`（第 183 行）

* `|\mathcal{A}^{\text{view}}|=180` → `=144`（第 186 行）

* `180 维向量` → `144 维向量`（第 211 行）

* `180 动作空间` → `144 动作空间`（第 214 行）

* 成本向量 `180 维` → `144 维`（第 244-246 行）

* `180 项` → `144 项`

**修改 12**：`5×3×4×3=180` → `4×3×4×3=144`。

### 第 2.7 节：表示错配误差的形式化（第 292-306 行）

**修改 13**：更新示例中的视图类型名称和 outcome 名称：

* `τ_t^+ = CausalChain` 而 `τ̂_t = Timeline` → `τ_t^+ = DependencyChain`，`τ̂_t = TemporalTrace`

### 第 2.8 节：推理流程与复杂度（第 308-331 行）

**修改 14**：检查并更新任何 `180`、`failure`、`state-change`、`success`（作为outcome filter时）或旧视图类型名称的引用。

### 第 1 节：引言（第 1-31 行）

**修改 15**：第 17-18 行：

```
旧："视图类型(时间线、状态表、动作与结果、因果链、差分)"
新："视图类型(时间轨迹、动作效果、实体状态、依赖链)"
```

***

## 量化变化汇总

| 项目              | 旧                                                                   | 新                                                         |
| --------------- | ------------------------------------------------------------------- | --------------------------------------------------------- |
| 视图类型数量          | 5                                                                   | 4                                                         |
| 视图类型名称          | Timeline, StateTable, ActionOutcome, CausalChain, Diff              | TemporalTrace, ActionEffect, EntityState, DependencyChain |
| Outcome Type 数量 | 6 (SUCCESS, FAILURE, NO\_CHANGE, STATE\_CHANGE, EXCEPTION, UNKNOWN) | 3 (exception, state\_update, no\_observed\_change)        |
| Outcome Filter  | {all, failure, state-change, success}                               | {all, exception, state\_update, no\_observed\_change}     |
| 动作空间大小          | 180 (5×3×4×3)                                                       | 144 (4×3×4×3)                                             |
| 渲染器             | Render\_tl, Render\_st, Render\_ao, Render\_cc, Render\_df          | Render\_tt, Render\_ae, Render\_es, Render\_dc            |

***

## 实施顺序

1. **第 2.2 节**：更新 outcome\_type 描述（三类定义）
2. **第 2.3 节**：更新 T 集合、outcome filter 值、动作空间计数（180→144）
3. **第 2.4 节**：重写表 1，重写 5→4 个形式化定义（含新 outcome 名称），删除 Diff
4. **第 2.5 节**：更新渲染器描述
5. **第 2.6 节**：更新所有 180→144 计数
6. **第 2.7、2.8 节**：更新示例
7. **第 1 节**：更新高层次视图类型列表
8. **最终检查**：搜索文档中剩余的旧名称

***

## 不修改的部分

* 代码库（`view_types.py`、提取器、渲染器、规划器等）——本次仅修改文档

* 范围轴（`S = W × C`）、粒度（`G`）及其定义

* 整体训练管线（蒸馏 + DPO）

* 表示错配误差形式化（RMR）

* 预算对齐方法

* 推理复杂度分析

