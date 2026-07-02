# MemCompiler:面向长时程智能体记忆的任务条件光学视图编译

## 1 引言

基于大语言模型的长时程智能体,其决策轨迹在网页操作、软件工程、工具调用与开放环境探索等任务中已普遍跨越数十乃至数百步。在这样的规模之下,决策质量不仅取决于模型的即时推理能力,亦在相当程度上取决于它如何利用一段持续增长的交互历史。agent memory 正是在这一需求下从一个辅助性的上下文缓冲,逐步演化为决定系统能力上限的核心组件,并催生了近年围绕其结构、策略与介质的大量研究。

这些工作大致可归为三条主线。第一条关注 memory 的组织形式,将原始历史压缩为层级摘要、时间树、知识图谱或事实库等持久化结构,并在其上设计相应的检索机制。第二条将 memory 视作可训练策略,在稀疏任务奖励下学习何时写入、更新、删除与检索。第三条主线则直接深入到历史的表示介质本身:近期以 AgentOCR 为代表的 optical memory 研究表明,将交互轨迹渲染为紧凑图像并交由视觉语言模型在图像空间中直接读取,其信息密度、token 经济性与长历史稳定性均明显优于纯文本上下文。三条主线合力推动 agent memory 从被动缓冲演化为结构化、可训练且兼顾效率的子系统,也共同指出了一个此前容易被忽略的事实:历史的表示介质与组织方式本身,而不仅是 memory 的存取机制,已是一阶决定 agent 性能的变量。

然而,若将视线从任何一条主线的内部移开、转而审视三者的共性,一个此前未被正面处理的问题便会浮现。无论表示介质是自然语言摘要、层级结构、事实图谱,还是紧凑的光学压缩,现有 memory 方法大都倾向于把历史收敛到某一种固定的表示家族之中,并默认后续所有决策都应在这一家族之内直接消费同一份 memory。我们对长时程基线的失败分析表明,这一假设在实际任务中并不稳固。我们计划在 WebArena、SWE-bench Verified 与 OSWorld 三个基准上,对一个配备层级 memory 的 ReAct 强基线抽取其失败轨迹并逐案审查其决策点,用以识别如下共同模式:**正确决策所需的证据既已保存在 memory 之中,亦已被检索进入工作上下文,policy 却最终未能据此作出正确动作**。在这些案例中,被检索的内容承载着必要信息,却未以当前子任务所要求的关系结构呈现:循环检测本该看到动作与后果的对齐,系统却返回一段按时间排列的自然语言摘要;root cause 定位本该沿一条因果链回溯,系统却给出一张对象级状态表。我们将这一失败模式命名为**表示错配 (representation mismatch)**,用以与既有错误分析中占主导的检索缺失、存储失败相区分。

表示错配并非某一种介质内部的问题,而是跨越上述所有主线的共有现象。于自然语言摘要,它表现为信息散布于段落却未被正确聚焦;于层级树与知识图谱,它表现为节点已命中但关系未被显化;于光学 memory,它表现为历史已被渲染但布局与当前子任务不匹配。换言之,只要 memory 一旦写入便以一种固定的关系结构被所有下游决策共享,无论该结构以何种介质承载,至少一类子任务都将被系统性地服务不足。进一步的分析显示,不同决策点对同一段历史所要求的关系结构往往存在质的差异:循环检测依赖时序关系,目标比较依赖状态差分,失败归因依赖动作与结果的对齐,root cause 分析则要求一条局部因果链。因此,**表示错配并非任一主线内部的工程瑕疵,而是"固定表示家族"这一跨主线共同假设的结构性后果**,也正因如此,它无法通过仅在介质层面的改进加以消除。

这一判断引出本文的核心主张:**memory 表示的价值不在于被固化为某一种压缩形态,而在于能否根据当前子任务动态显化最相关的关系结构**。在此视角之下,原始事件流被视作历史的唯一真实来源,每一步真正进入 policy 的表示则是从事件流中按需编译而出的关系视图。同一段历史因此得以承载多种视图,而在视图之间的选择本身,便构成了智能体决策过程的一部分。

一旦表示被允许随任务动态变化,所采用的介质便需要与"动态显化关系结构"这一目标协同设计。我们认为光学介质对此具有独特价值,但其价值并非继承自既有 optical memory 工作,而是源于所需呈现关系的本质:时序条带的事件排布、动作分组的层级卡片、实体状态的序列对齐、依赖链的锚点回溯,都是显式的**二维空间关系**。文本介质必须把这些空间关系线性化为 token 序列,每一组关系都需要额外的引导性措辞方可被重建,既消耗 token 预算,亦令局部强调与全局布局变得脆弱。光学介质则能以空间邻近性直接承载这些关系,允许 VLM 在视觉层面一次性捕获。由此,光学不是可有可无的工程选项,而是承载任务条件下多种关系视图的自然载体——这正是我们在方法层面坚持以光学视图作为 $\pi_{\text{task}}$ 消费表示的理由。

我们将上述主张实例化为 **MemCompiler**,一个面向长时程智能体的任务条件光学视图编译框架。MemCompiler 在形式上定义一个离散的视图动作空间 $\mathcal{T} \times \mathcal{S} \times \mathcal{G}$,三个轴分别刻画视图类型(时间轨迹、动作效果、实体状态、依赖链)、历史范围与编译粒度。每一决策步,**视图规划器 (view planner)** 以当前 observation 与任务目标为条件预测视图动作,**视图编译器 (view compiler)** 继而将选定的事件子集渲染为一张布局保留的光学视图,由冻结的视觉语言模型作为下游任务策略直接消费。视图规划器的训练始终不更新 target VLM;它先以 action-conditioned view teacher 的 144 类软标签进行蒸馏得到 D1 初始化,随后在冻结 task policy、view compiler 与 event extractor 的前提下,仅对轻量 planner 执行稀疏奖励的 grouped on-policy GRPO 精调。

两项设计选择使 MemCompiler 明确有别于既有 memory 工作。其一,被适配的对象是施加于历史之上的**关系结构**,而非检索条目的子集,亦非单一介质下的固定布局。即便检索输出完全一致,不同视图仍会暴露不同的关系,从而诱发不同的 policy 行为;实验中我们将通过"固定证据子集、变化视图类型"的受控对比直接验证这一性质。其二,视图先由结构化抽取器固化关系结构,再由神经精修模块负责局部优化,最终统一渲染为光学布局;此一流程使视图类型之间的差异必然呈现于结构与视觉两个层面,而不至退化为措辞的变体或同一图像的不同标题。

为使表示错配的分析不止于聚合成功率,我们进一步将其分解为三类正交误差,分别对应视图动作空间三个轴上的误选:**视图类型错配 (view-type mismatch)**、**范围错误 (scope error)** 与**粒度错误 (granularity error)**。这一分解提供了一套在检索中心评测之外的诊断协议,使长时程决策失败得以被归因到具体的表示决策上;它被用作聚合成功率的互补诊断,而非一项独立于其的替代指标。

围绕上述方法与诊断,我们在 WebArena、SWE-bench Verified 与 OSWorld 三个基准之上,将 MemCompiler 与覆盖前述三条主线的固定表示 memory 基线进行系统对比,所考察的基线既包含文本摘要与层级结构,也包含以单一 optical history 为代表的光学 memory。所有比较均在上下文预算对齐的前提下进行。除聚合成功率之外,实验设计专门围绕本文核心主张展开两类对照。其一为受控对比:在相同检索证据子集之下仅变化视图类型,以此分离"视图本身"与"检索及介质"各自对下游性能的贡献。其二为沿视图动作空间三轴展开的系统消融,以检验最优视图配置在子任务之间是否存在系统性差异,并由此判断任何单一固定配置——无论其介质为文本抑或光学——是否足以匹配任务条件下的动态选择。

综上,本文的主要贡献可概括为以下三点。

1. 我们把**表示错配**确立为长时程 agent memory 中一类跨越介质的独立失败模式,其特征是正确证据已被检索入上下文,但关系结构与当前子任务不匹配。我们进一步论证这一模式源于"固定表示家族"这一跨主线共同假设,因此无法以检索或存储误差解释,亦无法通过仅在介质层面的改进加以消除。

2. 我们提出 **MemCompiler**,一个以任务条件下的关系视图编译取代固定 memory 表示的框架。它以离散视图动作空间与可训练视图规划器将"如何看历史"显式纳入智能体的决策链条;在方法层面,我们进一步以光学视图作为多种关系结构的统一载体,借助视觉通道对二维空间关系的天然敏感性,把关系的动态显化与介质的紧凑承载统一起来。

3. 我们给出**表示错配沿类型、范围、粒度三轴的分解**及其评测协议,并在三个长时程基准上设计了受控对比与系统消融,以检验任务条件下的多光学视图在预算对齐条件下相对各类固定视图基线(含文本摘要、层级结构与单一光学 history)的优势。

## 2 方法

本节展开 MemCompiler 的完整定义。2.1 先给出整体决策过程与两条结构性不变量,为其后各模块设定接口;2.2 将交互历史形式化为事件流,以其作为所有光学视图的唯一来源;2.3 定义施加于事件流之上的视图动作空间;2.4 与 2.5 分别给出四类视图的形式化目标及其光学编译器的具体实现;2.6 介绍规划器的学习过程;2.7 刻画表示错配误差的形式化;2.8 最后讨论推理流程与复杂度。

### 2.1 框架总览与决策过程

MemCompiler 将长时程智能体的单步决策重构为两个串联阶段:**光学视图编译**与**视觉任务执行**。给定时刻 $t$ 的 observation $o_t$、任务目标 $g$ 以及截至该时刻的原始事件流 $\mathcal{E}_{\le t}$,系统先产出一个视图动作 $a_t^{\text{view}} \in \mathcal{A}^{\text{view}}$,视图编译器据此将选定的事件子集渲染为光学视图 $V_t$,最终由一个视觉语言模型充当任务策略,在 $V_t$ 之上决定环境动作 $a_t^{\text{env}}$。该过程可紧凑地写作

$$
z_t = \mathrm{Enc}(o_t, g, \mathcal{E}_{\le t}),
\quad
a_t^{\text{view}} = \pi_{\text{view}}(z_t),
\quad
V_t = \mathcal{C}_{\text{opt}}(\mathcal{E}_{\le t}, a_t^{\text{view}}),
\quad
a_t^{\text{env}} = \pi_{\text{task}}(o_t, g, V_t),
$$

其中 $\pi_{\text{view}}$ 为视图规划器,$\mathcal{C}_{\text{opt}}$ 为光学视图编译器,$\pi_{\text{task}}$ 则是消费光学视图的视觉任务策略。环境执行 $a_t^{\text{env}}$ 之后返回新的 observation 与反馈,对应事件被追加至事件流,即 $\mathcal{E}_{\le t+1} = \mathcal{E}_{\le t} \cup \{e_{t+1}\}$。

这一流程与引言所批评的**固定表示家族—检索—执行**范式之间存在一条根本差异。后者默认历史一旦写入即以某种固定表示被所有下游决策共享,任务差异完全由检索或操作策略吸收;MemCompiler 则解除了这一隐含契约,使进入 $\pi_{\text{task}}$ 的 memory 表示 $V_t$ 不再是 memory 子系统的固定输出,而是 $\pi_{\text{view}}$ 每一步重新作出的任务条件决策。由此,"如何看历史"与"在历史之上做什么"被解耦为两个可各自优化的问题:前者对应表示策略,后者对应行动策略。$V_t$ 以光学而非文本形式被消费,这一选择沿袭引言中关于二维空间关系的论证——表格对齐、箭头依赖与局部高亮等关系若经线性文本呈现,会被拉平为 token 序列,而在 VLM 所处理的图像空间中则可被视觉通道一次性捕获。这一设计的技术细节将在 2.5 节进一步展开,其必要性亦将由实验中光学视图与等预算文本视图的对照加以检验。

在上述架构之下,系统维持两条结构性不变量。其一,事件流 $\mathcal{E}$ 是历史的唯一真实来源:任何光学视图都可在任意时刻从 $\mathcal{E}$ 重新编译出来,视图之间的一致性由底层事件流担保,而不依赖任何高层结构或已渲染产物的持久稳定性。这一性质使 MemCompiler 在机制层面区别于以固定高层结构(摘要、树、图)作为唯一真相来源的方法:在后一类方法中,一旦该结构与当前子任务不匹配,唯一的补救便是重建整个结构。其二,编译过程 $\mathcal{C}_{\text{opt}}$ 幂等且无副作用:$V_t$ 不写回 $\mathcal{E}$,某一步视图选择上的错误因此不会污染 memory substrate,尽管我们承认它仍可能通过一个错误的环境动作间接改变后续事件流。两条不变量共同确保"视图"是一种工作表示而非长期状态,后续各模块据此展开。

### 2.2 事件流形式化

我们将智能体的交互轨迹建模为一段时间有序的事件序列

$$
\mathcal{E} = \{e_1, e_2, \ldots, e_T\},
\quad
e_t = (o_t, a_t, y_t, r_t, m_t),
$$

其中 $o_t$ 为 observation,$a_t$ 为该步执行的环境动作,$y_t$ 为动作结果或工具返回,$r_t$ 为奖励或任务信号,$m_t$ 则收纳时间戳、对象 ID、模块标签等元信息。为使不同光学视图能从同一事件流中抽取出结构各异的关系,我们进一步为每个事件构造一段轻量的结构化描述

$$
\tilde{e}_t = (\textsf{time},\ \textsf{entity},\ \textsf{act\_type},\ \textsf{outcome\_type},\ \Delta s_t,\ \textsf{tags}),
$$

其中 $\textsf{entity}$ 标识事件涉及的对象或模块,$\textsf{act\_type}$ 将动作归入点击、输入、修改、提交、检索、修复等离散类别,$\textsf{outcome\_type}$ 归入三类互斥标签:$\textsf{exception}$ 仅限环境异常(如网页 error),$\textsf{state\_update}$ 表示产生可观测的状态变化(有有效 delta),$\textsf{no\_observed\_change}$ 表示无有效 delta 且无信息增益,$\Delta s_t$ 记录可观测的状态变化,$\textsf{tags}$ 则是用于范围索引的可组合标签。$\tilde{e}_t$ 由一个轻量的事件标注函数 $\phi$ 在线产出,即 $\tilde{e}_t = \phi(e_t)$。本文实现中,$\phi$ 采用 schema-constrained 的小型指令模型作为主抽取器(默认候选为 Qwen3-1.7B),确定性规则仅负责字段规范化、硬信号校验与模型输出缺失时的回退;其具体形式因基准而异,细节留至 2.5 节与附录。即便 $\phi$ 在个别字段上出错,误差亦不会扩散至原始事件——$\mathcal{C}_{\text{opt}}$ 在任何需要的时刻都可回退至 $e_t$ 本身。

值得强调的是,事件流本身并不预先施加任何关系结构:它既不排序为因果链,亦不聚合为状态表,仅维护原子事件及其结构化元数据。带关系结构的视图均不在此处被固化,而由 $\mathcal{C}_{\text{opt}}$ 在编译时依据当前任务显式构造,并在其上被渲染为光学图像。这一选择正是 2.1 节"视图是工作表示而非长期状态"在数据层面的具体实现,也构成引言所反对的"固定表示家族"之反面。

### 2.3 视图动作空间

把"如何看历史"这一决策重新纳入 policy 的决策链,首先需要为其设定一个定义域。我们将视图动作空间定义为三轴的笛卡尔积

$$
\mathcal{A}^{\text{view}} = \mathcal{T} \times \mathcal{S} \times \mathcal{G},
$$

分别刻画视图类型、历史范围与编译粒度。

**视图类型** $\mathcal{T}$ 用以覆盖长时程决策中常见的关系结构。我们选择一个紧凑的四元集合

$$
\mathcal{T} = \{\textsf{TemporalTrace},\ \textsf{ActionEffect},\ \textsf{EntityState},\ \textsf{DependencyChain}\},
$$

其中各类型依次对应时间—动作—结果—状态变化序列、动作模式—尝试次数—结果历史、实体—属性变化序列,以及锚点事件—关联历史事件链,其形式化将在 2.4 节展开。这一集合被有意定位为**可操作的最小覆盖集**,而非穷尽式分类,其合理性由两条原则支撑。一是**正交性**:任意两种类型在其主导关系结构上均不可互相退化。二是**覆盖性**:我们将结合 pilot study 中的表示错配失败案例逐案归类,检验四类是否能覆盖主要错配模式,未被覆盖的少数案例将在附录中报告。

**历史范围** $\mathcal{S}$ 是作用于事件流的可组合过滤器 $\sigma \colon \mathcal{E}_{\le t} \to \mathcal{E}_\sigma \subseteq \mathcal{E}_{\le t}$,参数化为两项互相正交的选择。时间窗口 $w \in \{k_1, k_2, \text{all}\}$ 决定保留最近若干步或全部历史;结果过滤 $c \in \{\text{all},\ \text{exception},\ \text{state\_update},\ \text{no\_observed\_change}\}$ 决定是否按 $\textsf{outcome\_type}$ 进一步筛选。两者组合给出 $\sigma = (w, c)$。

我们不将开放世界实体选择纳入视图动作空间。事件中的 $\textsf{entity}$ 字段仍由标注函数 $\phi$ 轻量抽取,但仅作为渲染阶段的视觉提示使用:当某一事件涉及的实体与当前 observation、任务目标或最近动作目标存在重叠时,渲染器可对该事件进行局部高亮,而不会据此删除其他事件。由此,实体信息帮助视觉注意力分配,但不改变 MemCompiler 的核心视图动作空间。

**粒度** $\mathcal{G} = \{\text{coarse}, \text{medium}, \text{fine}\}$ 控制事件在光学视图内部的压缩程度:coarse 偏向类别聚合与关键转折点的保留,medium 保留完整结构同时合并冗余条目,fine 不作压缩,只对原始事件重组布局。

三个轴全部离散化,使 $\pi_{\text{view}}$ 可直接建模为一个 144 类 categorical policy,避免对连续表示空间作过早的承诺。在本文的具体配置之下,$|\mathcal{A}^{\text{view}}| = 4 \times 3 \times 4 \times 3 = 144$,规模远小于典型检索 top-$k$ 组合所面临的爆炸。实现中仍可从 144 类联合分布边缘化得到 $\tau,\sigma,\gamma$ 三个轴上的诊断指标。

### 2.4 视图类型的形式化与编译目标

视图动作 $a_t^{\text{view}} = (\tau, \sigma, \gamma)$ 给定之后,视图编译器先以 $\sigma$ 过滤事件流得到 $\mathcal{E}_\sigma = \sigma(\mathcal{E}_{\le t})$,再按 $\tau$ 与 $\gamma$ 执行相应的抽取与渲染。为便于对照,表 1 概括四类视图的主导关系与典型子任务,下文再分别给出形式化。

| 视图类型 | 主导关系 | 典型子任务 |
|---|---|---|
| TemporalTrace | 时间—动作—outcome—delta 序列 | 循环检测、进度追踪、首次偏离定位 |
| ActionEffect | (动作类型+实体)→尝试次数→outcome/delta | 失败归因、无效操作识别、重复检测 |
| EntityState | 实体→属性变化序列 | 状态追踪、目标比较、对象生命周期分析 |
| DependencyChain | 锚点事件→关联历史事件链 | root cause 定位、失败传播分析、上下文回溯 |

**TemporalTrace 视图**按时间顺序呈现事件的主导属性,用以保留事件的先后关系与转折点位置。其 key 为时间/步数,value 为动作 + outcome_type + 可选 delta:

$$
V^{\textsf{TemporalTrace}} = \mathrm{Render}_{\text{tt}}\big(\mathrm{SortByTime}(\mathcal{E}_\sigma),\ \gamma\big).
$$

粒度 $\gamma$ 在此处控制两件事:是否按 $\textsf{outcome\_type}$ 聚合连续的同类事件,以及是否保留 $\textsf{tags}$ 高亮。典型表示形式如:Step 1 | go sink | state_update | agent.location → sink;Step 3 | put mug cab | no_observed_change | -。

**ActionEffect 视图**不关心事件的先后顺序,而以"动作类型 + 实体"为 key 将历史重新组织为按动作模式分组的视图。每个 (action_type, entity) 对收集该模式下的所有尝试,value 为尝试次数及每次的 outcome_type / delta:

$$
V^{\textsf{ActionEffect}} = \mathrm{Render}_{\text{ae}}\big(\mathrm{GroupByActionEntity}(\mathcal{E}_\sigma),\ \gamma\big),
$$

$\gamma$ 在此处决定是否折叠重复出现的 outcome 对。典型表示形式如:clean + mug: attempt 1 → state_update: mug.state → clean;put + mug: attempt 1 → no_observed_change, attempt 2 → state_update: mug.location → cabinet。

**EntityState 视图**以实体为 key,将历史重新组织为各实体 key → new_value 的变化序列。它不需要 old_value——之前的值可以从同一 entity/key 的历史 new_value 序列中自然推导。若记从 $\mathcal{E}_\sigma$ 抽取的状态变化集为 $\Delta = \bigcup_{e \in \mathcal{E}_\sigma} \Delta s_e$:

$$
V^{\textsf{EntityState}} = \mathrm{Render}_{\text{es}}(\Delta,\ \gamma),
$$

渲染器按实体聚类、按属性对齐、按时间排列,$\gamma$ 控制时间轴的采样密度。典型表示形式如:

```
mug:
  location: table → sink → cabinet
  state: dirty → clean
agent:
  location: kitchen → sink → cabinet
  holding: - → mug → -
```

**DependencyChain 视图**以锚点事件为 key,围绕该锚点从事件流中回溯关联的历史事件,以揭示事件的依赖上下文。锚点事件通常是:最新事件、最近的 exception、最近的 no_observed_change、最近涉及 task entity 的事件、或最近重复出现的动作/实体事件。它不是 outcome_type → events 的聚合,而是 current event → related previous events 的回溯。具体地,我们在结构化抽取阶段引入一个依赖回溯算子 $\kappa$:自锚点事件出发,沿 $\textsf{entity}$ 共享与 $\Delta s$ 依赖反向搜索,于 $\mathcal{E}_\sigma$ 内得到一组关联事件及链接类型:

$$
V^{\textsf{DependencyChain}} = \mathrm{Render}_{\text{dc}}\big(\kappa(\mathcal{E}_\sigma, o_t, g),\ \gamma\big).
$$

$\kappa$ 的职责被有意收紧为**关系结构的暴露**,而非因果判断:它仅沿事件依赖结构化地排列候选上游事件,既不输出关于 root cause 身份的最终结论,也不引入任何未来信息或任务标签。最终的 root cause 认定仍由下游 $\pi_{\text{task}}$ 在光学视图之上作出。链接类型包括:same_entity(同实体)、state_update_context(状态更新上下文)、prior_state_update(先前状态更新)、same_action_entity(同动作+实体)。典型表示形式为一张锚点事件—关联历史事件表:

| Anchor Step | Anchor Action | Anchor Outcome | Linked Step | Link Type | Linked Event Summary |
|---|---|---|---|---|---|
| Step 10 | put mug in cabinet | no_observed_change | Step 8 | same_entity: mug | take mug → agent.holding = mug |
| | | | Step 7 | state_update_context | go cabinet → agent.location = cabinet |
| | | | Step 5 | prior_state_update | clean mug → mug.state = clean |
| | | | Step 3 | same_action_entity | put mug in cabinet → no_observed_change |

四类视图共享同一输入 $\mathcal{E}_\sigma$,然而其抽取算子(分别为排序、按动作实体分组、$\Delta s$、$\kappa$)与渲染器 $(\mathrm{Render}_{\text{tt}}, \mathrm{Render}_{\text{ae}}, \mathrm{Render}_{\text{es}}, \mathrm{Render}_{\text{dc}})$ 各不相同,最终产出的是结构层面真正有差异的对象:每一类都对应一种二维布局模板,使其在图像空间中的视觉形态亦明显可分。这一形式化从机制上保证 2.7 节定义的视图类型错配刻画的是**关系结构层面的偏差**,而非文字表述上的差异或同一图像的不同标题。

### 2.5 光学视图编译器的实现

上一节给出了视图的形式化目标,接下来需要将这些目标落到一条可复现的编译管线之上。$\mathcal{C}_{\text{opt}}$ 采用**结构抽取—神经精修—光学渲染**的三阶段管线,从而在同一条管线之内同时控制视图类型之间的关系差异、视觉差异与 token 预算。此一管线的设计呼应引言第六段提出的介质要求:关系结构需由确定性的程序化过程硬性担保,视觉形态需在图像空间中直接承载二维关系,而不先经由长文本中介。

**结构化抽取器** $\mathcal{C}_{\text{ext}}$ 位于管线最上游。给定 $(\mathcal{E}_\sigma, \tau, \gamma)$,它执行 2.4 节对应类型的抽取算子,产出一个中间结构化对象:TemporalTrace 下为有序事件列表,ActionEffect 下为按动作实体分组的尝试记录集,EntityState 下为实体—属性变化序列,DependencyChain 下为锚点—关联事件表。关系结构的构造被完全交由 $\mathcal{C}_{\text{ext}}$ 完成,其目的在于使视图类型间的结构差异可由程序性步骤硬性担保,而不依赖语言模型的生成质量,亦杜绝 $\mathcal{C}_{\text{opt}}$ 内部引入任何超出 $\mathcal{E}_\sigma$ 的事件或判断。

**神经精修模块** $\mathcal{C}_{\text{ref}}$ 承接中间对象,仅承担三项受限任务:冗余条目的合并、关键区域的高亮,以及简短标签的生成。它不改变中间对象的关系结构,也不会引入任何不曾出现于 $\mathcal{E}_\sigma$ 的事件;在采样温度固定为零的条件下,其输出在同一输入下完全可复现。实现上,我们以一个独立训练的 7B 指令模型担任 $\mathcal{C}_{\text{ref}}$,并通过显式解码模板约束其输出布局。

**光学渲染模块** $\mathcal{R}$ 将中间结构化对象与神经精修模块产出的标签拼装为最终的二维光学图像 $V_t$。四类视图各自对应一套光学布局模板:TemporalTrace 采用横向时序条带配合事件徽章,ActionEffect 采用按(动作类型+实体)分组的尝试次数卡片,EntityState 采用按实体聚类的属性变化序列表,DependencyChain 采用锚点事件—关联历史事件表。这些模板共同构成一组有限的结构原语——表格、分栏、箭头、列表与高亮区——在渲染阶段被直接组装为图像,而不先经过长文本中介。下游 $\pi_{\text{task}}$ 采用开源视觉语言模型(默认配置为 7B 或 13B 级别的 VLM),在图像空间中直接解读 $V_t$。

**对单一光学表示的结构性分离**。将视图最终以图像呈现并不意味着 MemCompiler 在介质层面与既有 optical memory 工作共享同一设计;两者在两方面存在结构性分离。第一,后者倾向于把整段历史渲染为一张统一布局的图像,各决策步复用同一光学产物;MemCompiler 则在每步根据视图动作重新编译,使同一段历史得以按需呈现为四种结构不同的光学形态。第二,后者的视觉形态由历史本身决定,MemCompiler 的视觉形态则由视图类型决定:时间轨迹、动作效果、实体状态、依赖链之间的**视觉差异**是方法设计的一部分,而非渲染产物的副作用。由此,MemCompiler 所引入的"多视图"不是在单一 optical history 之上的模板扩充,而是对"表示介质不应固定承载单一关系结构"这一主张的方法实例化。

**预算对齐**。我们对光学布局中结构原语所覆盖的视觉区域与等效 token 预算作了校准,使得在相同 $\sigma$ 与 $\gamma$ 条件下,任意 $\tau \in \mathcal{T}$ 的最终视图在 VLM 输入的视觉 token 数上落于 $\pm 15\%$ 区间之内。此一校准构成 2.3 节与 2.8 节所述预算对齐比较的基础,其实际生效情况将在实验中作经验报告。

**幂等性**。在 $(\mathcal{E}_\sigma, \tau, \gamma)$ 给定的条件下,$\mathcal{C}_{\text{opt}}$ 的输出具有确定性:结构化抽取器与光学渲染模块本身是确定性函数,$\mathcal{C}_{\text{ref}}$ 的采样温度固定为零。由此,光学视图本身可复现,2.6 节的离线监督信号也得以建立在稳定的基础之上。

### 2.6 视图规划器与训练

视图编译器定义了"给定动作如何生成视图",下一步所要回答的则是"在每一步如何选出合适的动作"。这正是视图规划器 $\pi_{\text{view}}$ 的职责。

**规划器结构**。编码器 $\mathrm{Enc}$ 是一个轻量 Transformer,消费当前 observation 的摘要、任务目标、事件流末端的滑动窗口摘要,以及少量全局统计特征(如失败事件占比、状态变化占比、实体数与步数统计)。我们刻意不把完整事件流喂给 $\mathrm{Enc}$,一旦如此,规划器本身便会退化为一个重型上下文处理器,2.8 节所讨论的复杂度结论亦将随之失效。

$$
z_t = \mathrm{Enc}(o_t, g, \mathcal{E}_{\le t}).
$$

当前实现将 $\pi_{\text{view}}$ 设为 144 类联合分类器,直接输出完整视图动作空间上的 categorical 分布

$$
\pi_{\text{view}}(a \mid z_t), \qquad a \in \mathcal{A}^{\text{view}},\ |\mathcal{A}^{\text{view}}|=144.
$$

为保留可解释诊断,我们从联合 logits 对 $\tau,\sigma,\gamma$ 进行 log-sum-exp 边缘化,由此得到 view-type accuracy、scope accuracy 与 granularity accuracy。训练与推理则始终以 144 类联合动作作为主分布,避免三轴独立建模在联合概率上产生不一致。

**Step A: reference next action**。每个训练决策步 $t$ 首先保存一个 reference next action

$$
a_t^{\text{ref}} = \pi_{\text{ref-task}}(o_t, g, \mathcal{E}_{\le t}).
$$

由于许多任务的正确路径并不唯一,$a_t^{\text{ref}}$ 仅表示由强参考任务策略生成或人工修正的下一步参考动作,而非唯一真值动作。实现上将其规范化为 canonical JSON,例如

$$
\{\texttt{"action\_type"}:\texttt{"click"},\ \texttt{"target"}:\texttt{"..."},\ \texttt{"value"}:\texttt{null}\}.
$$

**Step B: action-conditioned view teacher**。随后调用强视图教师,其输入包含当前 observation、目标、截至当前的事件流、reference next action、target VLM 规格以及完整视图动作空间描述。教师只允许输出 view action 分布,不能生成、改写或泄露环境动作;不能把 reference next action 写入视图内容;不能使用未来信息。教师目标是选择**最小充分视图**:在能够帮助冻结 target VLM 做出 reference next action 的前提下,优先选择最低成本视图。

教师输出 top-3 或 top-5 soft labels

$$
q_T(a \mid t), \qquad \sum_{a \in \mathcal{A}^{\text{view}}} q_T(a \mid t)=1,
$$

其中稀疏 top-k 输出会被展开为 144 维向量。教师 rationale 仅保存到日志中,不喂给 planner。每个样本保存 $(z_t, q_T)$、teacher top actions 以及 logging-only rationales。

**Step C / D1: soft distillation**。第一阶段训练 planner 拟合教师软分布,只更新 $\mathrm{Enc}$ 与 $\pi_{\text{view}}$,不更新 target VLM:

$$
\mathcal{L}_{\text{distill}}
= \mathrm{KL}\big(q_T(\cdot \mid t)\ \|\ \pi_\theta(\cdot \mid z_t)\big)
+ \lambda_{\text{cost}}\sum_{a \in \mathcal{A}^{\text{view}}}
\pi_\theta(a\mid z_t)\,\widehat{C}_t(a).
$$

其中 $\widehat{C}_t(a)$ 是轻量结构成本,完全由事件流的结构统计与动作轴配置给出,不调用光学渲染器,也不估计视觉 token。具体地,对每个 scope 只统计一次其保留的事件数、状态变化数与失败数,再按视图类型和粒度施加轻量结构权重,得到

$$
\widehat{C}_t(a)
= \frac{
f_{\text{struct}}\big(\tau,\gamma,
|\mathcal{E}_{\sigma}|,\#\Delta s_{\sigma},\#\mathrm{fail}_{\sigma}\big)
}{
\max_{a'} f_{\text{struct}}\big(a',\mathcal{E}_{\le t}\big)
}.
$$

因此 D1 的成本项是状态相关但低延迟的 144 维向量,而不是高保真视觉 token 估计。之所以仍对 144 个动作形成成本向量,是因为成本正则采用 categorical policy 下的可微期望 $\sum_a \pi_\theta(a\mid z_t)\widehat{C}_t(a)$;但这里的 144 项都来自轻量结构统计,不会触发视图编译。蒸馏完成后,我们得到一个可直接评测的 D1 planner checkpoint,并冻结其分布作为后续 on-policy 强化阶段的 reference policy:

$$
\pi_{\text{D1}} \leftarrow \mathrm{stopgrad}(\pi_{\text{distill}}).
$$

**Step D2: sparse grouped on-policy GRPO**。在最终实现中,我们没有继续使用 DPO pair construction,而是从 D1 checkpoint 初始化出发,直接在 ALFWorld train split 上进行稀疏奖励的 on-policy rollout。训练时冻结 target 7B task policy、view compiler 与 event extractor/phi,仅更新 view planner;默认配置训练整个 planner 主体,同时也支持仅训练 action head 或 encoder + head。对于每个采样到的 task group $g$,planner 以 temperature $=1.0$ 从 144 类 categorical policy 中采样视图动作,冻结的 task policy 则以 deterministic decoding 执行环境动作。每条 trajectory 在 episode 结束后只接收终止奖励

$$
r_i \in \{0, R_s\}, \qquad R_s = 1 \text{ by default},
$$

其中成功取 $R_s$,失败取 0。对同一 task/sample 的多条 trajectories 做 group-wise reward normalization,得到

$$
A_i = \frac{r_i - \bar r_g}{s_g + \varepsilon},
\qquad
\bar r_g = \frac{1}{|g|}\sum_{j \in g} r_j,
\qquad
s_g = \mathrm{Std}\{r_j : j \in g\}.
$$

若某个 group 内 reward 全相同,则置 $A_i = 0$,此时该组仅通过 KL 与 entropy 项提供稳定化梯度。每条 trajectory 内所有 planner 决策步共享同一个 terminal advantage。记 rollout 时的行为策略为 $\pi_{\text{old}}$,当前待更新策略为 $\pi_\theta$,则每个采样动作的概率比为

$$
\rho_{i,t}
=
\exp\Big(
\log \pi_\theta(a_{i,t}\mid z_{i,t})
-
\log \pi_{\text{old}}(a_{i,t}\mid z_{i,t})
\Big).
$$

我们采用 PPO-style clipped surrogate 更新 sampled view action 的 log-probability,并加入相对于 D1 reference policy 的 full categorical KL 与 entropy bonus:

$$
\mathcal{L}_{\text{GRPO}}
=
- \sum_{i,t}
\min\Big(
\rho_{i,t} A_i,\,
\mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) A_i
\Big)
+ \beta_{\text{KL}}
\sum_{i,t}
\mathrm{KL}\big(
\pi_{\text{D1}}(\cdot\mid z_{i,t})
\;\|\;
\pi_\theta(\cdot\mid z_{i,t})
\big)
- \beta_H
\sum_{i,t}
\mathcal{H}\big(\pi_\theta(\cdot\mid z_{i,t})\big).
$$

这一目标保留了 D1 蒸馏得到的关系归纳偏置,同时允许 planner 通过完整任务成败的稀疏反馈,学习哪些视图更能帮助冻结的 task VLM 完成整段任务。验证阶段 planner 改用 argmax,task policy 保持 deterministic decoding。实现中我们记录 train/val success、KL to D1、entropy、view action distribution、argmax changed rate、valid action rate、parse failed rate、snapped action rate 等指标;当前 ALFWorld 主配置默认采用 `group_size=16`、`samples_per_iteration=8`、`max_steps=50`、`lr=3e-6`、`clip_eps=0.2`、`kl_coef=0.2`、`entropy_coef=0.003`、`update_epochs=1`、`val_every=5` 与 `val_games=140`。

该训练范式与既有可训练 memory 方法的差异在于,监督与奖励信号始终作用于**关系结构的选择**(即视图动作),而非作用于检索项集合或 memory 操作序列。target VLM 始终被冻结;on-policy rollout 只更新轻量 planner,不回传到 task VLM,也不改写 view compiler 或事件抽取器。

### 2.7 表示错配误差的形式化

为使引言中提出的三类表示错配误差落至可测量的定义,我们给出如下形式化。记 $a_t^{\star} = (\tau_t^{\star}, \sigma_t^{\star}, \gamma_t^{\star})$ 为时刻 $t$ 的 teacher top-1 view action,即 $a_t^{\star} = \arg\max_a q_T(a\mid t)$。它不是绝对真值视图,而是相对于给定 reference next action 与 action-conditioned view teacher 的任务条件代理目标。记 $\hat{a}_t = (\hat\tau_t, \hat\sigma_t, \hat\gamma_t)$ 为 $\pi_{\text{view}}$ 的实际预测;在 GRPO 阶段,我们还额外记录其相对于 D1 reference policy 的 KL 与 argmax changed rate,以刻画 on-policy 更新导致的分布漂移。

真实的错配往往同时涉及多个轴。为得到一个可操作的诊断量,我们采用**层级归因协议**,按 $(\tau, \sigma, \gamma)$ 的轴向顺序将每个失败决策点唯一归入其中一类。这是一种便于统计与消融的诊断约定,而非对真实失败"只由单轴导致"的断言。在该约定之下:**视图类型错配**归入 $\hat\tau_t \neq \tau_t^{\star}$ 且由此导致 $\pi_{\text{task}}$ 输出错误动作的事件,刻画关系结构层面的误选,典型情形如 $\tau_t^{\star} = \textsf{DependencyChain}$ 而 $\hat\tau_t = \textsf{TemporalTrace}$;**范围错误**归入 $\hat\tau_t = \tau_t^{\star}$ 但 $\hat\sigma_t \neq \sigma_t^{\star}$ 所致的失败,对应"类型选对而历史窗口或过滤器设置不当"的情况;**粒度错误**归入 $\hat\tau_t = \tau_t^{\star}$ 且 $\hat\sigma_t = \sigma_t^{\star}$、但 $\hat\gamma_t \neq \gamma_t^{\star}$ 所致的失败,对应"类型与范围皆对而压缩级别不匹配"的情况。

在此归因之上,我们将基准上的表示错配率定义为

$$
\mathrm{RMR} = \frac{1}{|\mathcal{F}|} \sum_{t \in \mathcal{F}} \mathbb{1}[\hat{a}_t \neq a_t^\star],
$$

其中 $\mathcal{F}$ 是 $\pi_{\text{task}}$ 输出错误动作的决策点集合。RMR 与聚合成功率**互补**:成功率衡量最终任务表现,RMR 则在失败决策点内部诊断表示选择是否与 teacher-implied target view 一致;两者配合使用,可将"方法整体变好"与"表示选择变好"两类进步加以区分。除 RMR 之外,我们还单独报告三轴各自相对于 teacher top-1 的一致率(view-type accuracy、scope accuracy、granularity accuracy),并在 GRPO 阶段报告相对于 $\pi_{\text{D1}}$ 的 KL 与 argmax changed rate,以支撑更细粒度的消融。

需要指出的是,$a_t^\star$ 的构造同时依赖于 reference next action 的质量、teacher 的覆盖能力与标注稳定性,因此 RMR 应被理解为**相对于给定参考策略与 teacher 标注器的一致性度量**,而非绝对真值。实验中,我们将对 reference policy、teacher 配置与 KL regularization 强度同时作系统的敏感性分析。

### 2.8 推理流程与复杂度

训练机制已定义完毕,我们转回推理阶段,给出其执行顺序与资源画像。推理时不调用 view teacher,不枚举候选视图,也不调用 target-VLM verification。系统只执行四步:

$$
z_t=\mathrm{Enc}(o_t,g,\mathcal{E}_{\le t}),\qquad
a_t^{\text{view}}=\arg\max_a \pi_\theta(a\mid z_t),
$$

$$
V_t=\mathcal{C}_{\text{opt}}(\mathcal{E}_{\le t},a_t^{\text{view}}),\qquad
a_t^{\text{env}}=\pi_{\text{task}}(o_t,g,V_t).
$$

系统额外维护事件流末端的一个滑动窗口缓存,用以在相邻两步之间重用 $\textsf{tags}$ 与 $\Delta s$ 的抽取结果。

**复杂度分析**。以 $N_t = |\mathcal{E}_{\le t}|$ 记事件流长度,$B$ 记编码器滑动窗口长度。编码器开销为 $O(B)$,与 $N_t$ 解耦;结构化抽取器对 $\mathcal{E}_\sigma$ 的处理为 $O(|\mathcal{E}_\sigma|)$;神经精修模块 $\mathcal{C}_{\text{ref}}$ 与光学渲染模块 $\mathcal{R}$ 的开销仅与最终视图的视觉 token 预算 $|V_t|$ 成正比,与 $N_t$ 无关。综合得

$$
O(B + |\mathcal{E}_\sigma| + |V_t|).
$$

在默认的 bounded scope 配置下($w \in \{k_1, k_2\}$,并附加实体或结果过滤),$|\mathcal{E}_\sigma|$ 由时间窗口与 token 预算共同截断,不随 $N_t$ 无界增长,因此单步延迟在历史长度增长时保持稳定。这一经验稳定性将在实验中直接测量,并与可索引的固定 memory 基线在相同实现条件下作延迟曲线对比,而非先验声称复杂度上的严格优势。

**跨介质的预算对齐**。为使 MemCompiler 与各类固定视图基线的对比结果可信,比较时所有方法被强制使用同一总视觉 token 预算 $B_{\text{tot}}$ 与同一 $\pi_{\text{task}}$,无论其表示介质为文本摘要、层级结构还是单一光学 history。文本类基线将 $B_{\text{tot}}$ 折算为等效文字 token 以呈现其固定摘要或结构;光学类基线将 $B_{\text{tot}}$ 整体用于某一固定 $\tau$ 下的图像;MemCompiler 则在 $\pi_{\text{view}}$ 的控制下,每步从 $B_{\text{tot}}$ 中分配视图编译预算。由于 2.5 节所述的视觉 token 校准已将各类型视图在相同 $\sigma$ 与 $\gamma$ 下的占用差异压在 $\pm 15\%$ 以内,上述分配不会因 $\tau$ 变化而引入系统性偏差;文本—光学跨介质的预算换算方式亦将在附录中给出明确协议,以保证最终成功率的差异可被归因到表示选择本身,而非预算分配或介质换算的不均。
