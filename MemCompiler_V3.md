# MemPrism：面向长时程智能体的任务条件光学记忆编译

> 文档范围：本文描述当前代码中已经落地的 MemPrism V3，并覆盖三条已实现路径：ALFWorld、official ALFRED/EB-ALFRED 与 Mind2Web。三者共享 EventStream、144 类视图动作、确定性光学编译器和轻量视图规划器，但环境观测、Phi 事件适配、训练信号与评测协议不同。本文只陈述代码已经支持的机制，不把离线回放结果外推为在线成功率，也不把某一基准的工程规则写成通用假设。

## 1 引言

长时程智能体需要在持续增长的交互历史上反复决策。随着轨迹从数步扩展到数十乃至数百步，系统面临的不再只是“是否保存了某条信息”，还包括“以什么结构把已保存的信息呈现给当前策略”。时间顺序、重复尝试、实体状态和局部依赖分别服务于不同的决策需求；如果所有步骤都消费同一种固定布局，即使所需事件已经存在于记忆中，关键关系仍可能被其他内容淹没。

我们将这种现象称为表示错配（representation mismatch）：决策所需的历史证据存在，但工作记忆没有显化当前决策最需要的关系结构。它不同于存储失败，也不等同于检索缺失。例如，在 ALFWorld 中判断容器是否已经打开更需要实体状态链；在 ALFRED 中识别重复的无效抓取更需要按动作效果聚合；在 Mind2Web 中判断表单值、下拉选择或页面阶段是否改变，则更需要网页状态变化和最近交互的组合。固定时间线可以保存这些事件，却未必以最容易使用的方式组织它们。

MemPrism 的核心思想是将长期保存的事件与每一步使用的记忆视图解耦。系统把时间有序的 EventStream 作为历史的唯一来源，不把某一张摘要图或某一种关系结构写回长期记忆。每个决策步，轻量视图规划器根据当前观测、任务目标和事件统计选择一个离散视图动作；确定性编译器再从同一事件流生成一张任务条件光学视图，供冻结的视觉语言模型（VLM）读取。系统学习的是“当前应该如何看历史”，而不是重新训练任务 VLM 或永久改写历史。

选择光学视图并不意味着默认断言图像一定优于文本。这里更具体的动机是：时间条带、分组卡片、状态变化链和锚点回溯天然具有二维布局。将这些关系直接编码为空间邻近、分组、箭头和高亮，可以避免先生成一段长自然语言摘要，再要求 VLM 从线性文本中重建同样的结构。光学视图是否带来任务收益，仍需通过与固定视图及文本历史的受控实验验证。

当前系统以四类关系视图为基础：TemporalTrace 保留时间顺序，ActionEffect 聚合同类动作的历史效果，EntityState 展示实体相关状态的变化链，DependencyChain 以最新事件为锚点组织相关上下文。视图类型与三种时间窗口、四种结果过滤器和三种粒度组合，形成 144 个联合视图动作。规划器在评测时使用贪心选择，在 grouped GRPO rollout 中从同一 144 类分布采样。

三套基准用于验证同一记忆接口在不同交互形态下的适配能力。ALFWorld 是带 admissible commands 的在线文本具身环境；ALFRED 是同时包含 RGB、文本反馈和模拟器状态的在线视觉具身环境；Mind2Web 是基于网页快照和人类操作轨迹的离线回放环境。MemPrism 在三者间共享视图空间和渲染语法，但分别使用文本 Phi、同步的两阶段多模态 Phi，以及面向 HTML 差分的网页 Phi。

本文的技术贡献可概括为三点。

1. 我们把长时程记忆中的关系呈现建模为显式的视图决策问题，并以 EventStream—ViewAction—OpticalView 接口将长期历史与工作视图解耦。

2. 我们实现了由四类关系视图、12 种范围和三种粒度组成的 144 类联合动作空间，以及跨 ALFWorld、ALFRED 和 Mind2Web 共享的确定性光学编译器。

3. 我们为三类输入建立基准条件事件适配器，并提供从动作条件软标签监督初始化到 ALFWorld/ALFRED grouped GRPO 的训练路径；Mind2Web 当前使用离线专家轨迹上的视图教师监督训练。

## 2 统一方法

### 2.1 问题设定与决策流程

在第 \(t\) 个任务决策点，智能体拥有当前观测 \(o_t\)、任务目标 \(g\) 和此前事件流 \(\mathcal{E}_{<t}\)。MemPrism 先编码紧凑状态特征，选择视图动作并编译历史：

$$
z_t=\mathrm{Enc}\!\left(o_t,g,\mathrm{Summary}(\mathcal{E}_{<t})\right),
$$

$$
a_t^{\mathrm{view}}\sim\pi_{\mathrm{view}}(\cdot\mid z_t),\qquad
V_t=\mathcal{C}_{\mathrm{opt}}\!\left(\mathcal{E}_{<t},a_t^{\mathrm{view}},g\right).
$$

任务策略随后根据当前任务输入和编译视图产生环境动作：

$$
a_t^{\mathrm{env}}
=\pi_{\mathrm{task}}\!\left(X_t,g,H_t^{\mathrm{text}},V_t\right),
$$

其中 \(X_t\) 是基准相关的当前观测：ALFWorld 使用文本观测，ALFRED 使用当前 RGB 与文本观测，Mind2Web 使用紧凑网页快照。\(H_t^{\mathrm{text}}\) 是各评测脚本保留的短期文本历史，它补充最邻近的动作和反馈；\(V_t\) 负责组织更长范围的结构化事件。

在线环境与离线回放在动作之后分叉：

$$
\text{online:}\quad
(o_{t+1},r_t,m_t)=\mathrm{EnvStep}(a_t^{\mathrm{env}}),
$$

$$
\text{offline replay:}\quad
(o_{t+1},a_t^{\mathrm{ref}})=\mathrm{DatasetStep}(t+1).
$$

ALFWorld 和 ALFRED 执行模型动作并把真实环境结果写入事件流。Mind2Web 当前不执行真实浏览器动作：模型输出只用于与人类 gold action 比较，下一快照仍来自数据集；EventStream 追加的也是专家动作及其前后网页状态。这一 teacher-forced 设计保证不同模型看到同一历史，但它不是闭环网页控制。

系统维持两条不变量。第一，EventStream 是历史的唯一真实来源，任意视图都可从事件流重新编译。第二，编译结果不写回事件流；错误的视图选择可能影响当前任务动作，但不会直接篡改已经保存的历史事件。

### 2.2 统一事件流与基准条件 Phi

#### 2.2.1 原始事件与结构化事件

三套适配器都把一次已发生的交互保存为原始五元组：

$$
e_t=(o_t^{-},a_t,y_t^{+},r_t,m_t),
$$

其中 \(o_t^{-}\) 是动作前观测，\(a_t\) 是已执行动作或离线专家动作，\(y_t^{+}\) 是动作后观测或结果，\(r_t\) 是环境奖励或离线步骤标签，\(m_t\) 保存时间戳、数据集标识、目标实体、成功标志和其他适配器元数据。原始事件始终保留，使结构化抽取失败时仍可回退到原记录。

Phi 和确定性校验器把原始事件投影为：

$$
\tilde e_t=
(\textsf{time},\textsf{entity},\textsf{act\_type},
\textsf{outcome\_type},\Delta s_t,\textsf{tags},
\mathcal{B}_t,I_t,\mathcal{C}_t),
$$

其中 \(\mathcal{B}_t\)、\(I_t\) 和 \(\mathcal{C}_t\) 分别是可选实体框、事件图像和实体 crop。状态变化采用稀疏键值对：

$$
\Delta s_t=\{(k_j,v_j^{\mathrm{new}})\}_{j=1}^{n_t}.
$$

Phi 输出只需要 key 和 new value，不需要 old value。内部 StateDiff 类型为兼容其他数据源保留可选 old value，但当前核心渲染不依赖它。EventStream 为每个 key 维护最近值，删除空 key、无效值和完全重复项，并用有效 delta 对结果类型做一致性校验。

通用结果类型为 exception、state_update 和 no_observed_change。在线路径通常按下式对齐：

$$
\textsf{outcome\_type}=
\begin{cases}
\textsf{exception},&\text{环境明确报告异常或动作失败};\\
\textsf{state\_update},&\text{存在有效的新状态值};\\
\textsf{no\_observed\_change},&\text{其他情况}.
\end{cases}
$$

Mind2Web 是例外：离线数据中的每个专家步骤都被视为有效网页交互，因此除显式崩溃文本外保留 state_update 结果类型，即使 Phi 没抽取出特定 delta。这样不会把“网页步骤存在”错误等同于“六类语义 key 中必有一项变化”。

#### 2.2.2 ALFWorld：文本事件抽取

ALFWorld 的原始观测、admissible commands 和环境结果均为文本。Phi 采用单阶段 JSON 抽取，根据动作前文本、动作和结果文本输出 entity、act_type 与 delta_s。规则层负责动作类型、显式异常和实体提示等硬信号；模型负责补充语义状态变化。典型状态包括 location、held_object 和以对象名称为 key 的容器或物体状态：

    go to drawer 1
      location -> drawer 1
      drawer 1 -> closed

    take toiletpaper from drawer 2
      held_object -> toiletpaper
      toiletpaper -> removed from drawer 2

ALFWorld 没有 RGB 实体定位，因此结构化事件通常不包含 bbox 或 crop。其光学视图是由文本事件编译得到的二维记忆图，而不是环境相机画面。

#### 2.2.3 ALFRED：同步的两阶段多模态抽取

ALFRED 适配器在动作前后原子复制 RGB、元数据和实例检测，并记录帧哈希与元数据指纹。对于 find 类动作，若元数据已经变化而 RGB 哈希仍与动作前相同，环境至多执行两次 no-op 刷新。刷新后仍无法确认同步时，事件被标记为 stale frame，保留语义事件但跳过视觉定位。“动作前后图像相同”本身不是失败条件，因为合法动作也可能不产生明显相机变化。

当前 ALFRED 配置使用两阶段 Phi。第一阶段只输出 entity、act_type 和 delta_s；act_type 从当前动作名称复制最短动词短语，例如 pick up、put down、turn on 或 turn off。对象特定状态优先使用规范化实体名作为 key，同时保留 held_object 表示智能体持物状态：

    pick up the Ladle
      held_object -> ladle
      ladle -> be held

    put down the object in hand
      held_object -> none
      ladle -> on table

    turn on the Faucet
      faucet -> on

对于 EB-ALFRED，主实体必须与动作名称解析出的目标一致。last_action_success 为 0/false，或环境反馈明确包含 invalid、failed、failure、unsuccessful 时，事件被覆盖为 exception 且 delta 强制清空。系统不会仅因动作前后文本或图像相同而清空 delta。这一规则防止失败动作把 held_object=none 等假状态写入记忆。

第二阶段只对第一阶段产生并通过校验、且在动作后文本中仍可见的候选实体做视觉定位，最多保留三个。定位模型输出：

$$
[x_{\mathrm{left}},y_{\mathrm{top}},x_{\mathrm{right}},y_{\mathrm{bottom}}],
$$

坐标使用左上角为原点的 \(0\) 到 \(1000\) 归一化坐标系，再按图像宽高换算为像素。解析器拒绝非 JSON、非候选实体、重复实体、非数值坐标、退化框和越界框。定位失败只会令 \(\mathcal{B}_t\) 与 \(\mathcal{C}_t\) 为空，不能修改第一阶段的实体、动作类型或 delta。

#### 2.2.4 Mind2Web：网页状态差分

Mind2Web 的 Phi 输入不是整页原始 HTML。适配器优先使用 cleaned_html，并围绕正负候选元素的 backend_node_id 截取局部窗口；若 cleaned_html 不可用，则回退到 html_context snippets 或可序列化观测。当前事件被规范化为：

$$
e_t^{\mathrm{web}}=
(\textsf{before\_clean\_html},
\textsf{action},
\textsf{after\_clean\_html}).
$$

动作被规范化为 op、target 和 value。Phi 只允许使用六个固定 delta key：

$$
\mathcal{K}_{\mathrm{web}}={
\textsf{page\_state},
\textsf{overlay\_state},
\textsf{field\_value},
\textsf{choice\_value},
\textsf{result\_state},
\textsf{workflow\_state}
\}.
$$

它们分别表示页面/主内容变化，菜单或弹窗开关，输入字段值，选择控件值，结果列表变化和任务流程阶段变化。TYPE 通常产生 field_value，SELECT、单选、复选或建议项选择通常产生 choice_value，导航或主要内容切换产生 page_state。校验器会丢弃固定集合之外的 key 和空 new value。

网页动作元数据中的 op、target 和 value 被视为硬证据：规则层据此确定 entity 与 act_type；语义 delta 仍由 Phi 在固定六类 key 内抽取，并接受稀疏性与有效值校验。与 ALFRED 不同，Mind2Web 不做图像 bbox 抽取，因为当前回放路径的结构化历史来自 HTML 快照和候选元素，而不是动作后相机帧。

### 2.3 视图动作空间

视图动作写为：

$$
a_t^{\mathrm{view}}=(\tau_t,w_t,c_t,\gamma_t)
\in\mathcal{T}\times\mathcal{W}\times\mathcal{O}\times\mathcal{G}.
$$

四个轴分别为：

$$
\mathcal{T}=
\{\textsf{TemporalTrace},\textsf{ActionEffect},
\textsf{EntityState},\textsf{DependencyChain}\},
$$

$$
\mathcal{W}=\{\textsf{recent\_short}(6),
\textsf{recent\_long}(10),\textsf{all}\},
$$

$$
\mathcal{O}=
\{\textsf{all},\textsf{exception},
\textsf{state\_update},\textsf{no\_observed\_change}\},
$$

$$
\mathcal{G}=\{\textsf{coarse},\textsf{medium},\textsf{fine}\}.
$$

时间窗口与结果过滤器共同构成 12 种 scope，因此联合空间大小为：

$$
|\mathcal{A}^{\mathrm{view}}|=4\times3\times4\times3=144.
$$

训练和推理始终在 144 类联合分布上进行，三个轴的边缘分布只用于诊断。开放世界实体选择不属于该动作空间；active entity 仅可作为渲染高亮提示，不能删除其他事件。

编译器包含两个覆盖保护。第一，它会从完整事件流中补回与任务目标词项直接匹配的事件。第二，DependencyChain 无论 scope 如何都会保留最近两个事件作为当前上下文。因此，代码中的 scope 是主要选择范围，而不是绝对排他的硬掩码：

$$
\widehat{\mathcal{E}}_t=
\mathrm{Merge}\!\left(
\sigma_{w_t,c_t}(\mathcal{E}_{<t}),
\mathrm{TaskRelevant}(\mathcal{E}_{<t},g),
\mathrm{RecentContext}(\mathcal{E}_{<t},\tau_t)
\right).
$$

这两个保护不增加动作维度，但应在实验消融中与纯 scope 过滤区分开来。

### 2.4 四类光学视图与统一渲染语法

四类视图共享同一结构化事件流，但使用不同的确定性抽取器和渲染器。

| 视图 | 组织键 | 主要显示内容 | 粒度作用 |
| --- | --- | --- | --- |
| TemporalTrace | step/time | action、outcome、changes | coarse 合并较早的同实体同结果事件；medium 保留近期、变化与异常；fine 保留完整顺序 |
| ActionEffect | action group + entity | 历次 attempt、outcome、effect | coarse/medium 分别限制每组展示 4/6 次，fine 保留更多尝试 |
| EntityState | entity + delta key | new value 的时间变化链 | 聚焦 scope 内最近的有效状态变化，并受最大行数约束 |
| DependencyChain | latest anchor | 立即前驱、同实体或共享 delta key 的历史 | coarse/medium/fine 的链长上限分别为 6/8/10 |

TemporalTrace 按绝对事件 step 排序，每一行显示 step、原始动作名称、outcome 和 changes。对同一 key 连续观察到相同 new value 时，时间线隐藏重复显示，但底层 EventStream 不被修改。渲染器最多显示最近 12 行。

ActionEffect 按“规范化动作组 + 实体”聚合事件，并在每组内保留 attempt 编号、step、结果和可观测 effect。连续的 exception 或 no_observed_change 可在显示阶段合并，从而把重复无效操作显化为一个模式。渲染器优先展示包含异常、无变化或重复尝试的组，并最多显示 12 组。

EntityState 把 delta 按事件实体和 key 组织为 new value 序列。它不显示 old value，而是利用先后出现的 new value 自然形成状态链。例如：

    Faucet
      faucet: off (step 4) -> on (step 7)

    Ladle
      held_object: ladle (step 2) -> none (step 5)
      ladle: be held (step 2) -> on table (step 5)

    Search form
      field_value: 60602 (step 3) -> 94043 (step 8)
      choice_value: 25 miles (step 4) -> 50 miles (step 9)

DependencyChain 以当前可用事件中的最后一项为 anchor。抽取器先加入立即前一事件，再优先回溯与 anchor 共享实体或 delta key 的历史，若仍未达到链长上限，则按时间近邻补齐。该视图暴露的是局部依赖证据，而不是经过验证的真实因果图，因此不应把链接解释为因果结论。

三套基准严格共享 ALFWorld 版本的渲染不变量：

1. TemporalTrace 和 DependencyChain 的 changes 只显示 `key->new value`，不带实体名前缀，也不显示 old value。

2. EntityState 在每个实体下面显示 `key: new value (step a) -> new value (step b) -> ...`。

3. Phi 中的 entity、delta key 和视觉框各司其职。实体名用于分组与 crop 对齐，delta 只表示状态变化，框缺失不能改变语义 delta。

因此，基准适配发生在事件抽取层，而不是通过修改视图布局来实现。ALFWorld 的 held_object、ALFRED 的 faucet、Mind2Web 的 field_value 最终都进入同一渲染语法。

### 2.5 确定性光学编译器

当前共享编译过程为：

$$
V_t=
\mathcal{R}_{\tau_t}
\circ\mathcal{C}_{\mathrm{ext},\tau_t,\gamma_t}
\left(\widehat{\mathcal{E}}_t\right).
$$

第一步按 scope 过滤并执行覆盖保护；第二步由对应视图的确定性抽取器生成 IntermediateStruct；第三步附着可用的事件图像和实体 crop，并根据任务目标或 active entity 设置局部高亮；最后由固定布局渲染器生成 PIL 图像。ALFWorld 和 Mind2Web 通常只有文本结构，ALFRED 可以额外显示动作后观测与实体 crop，但三者的文本字段、箭头和状态链格式相同。

代码库保留可选 EventRefiner 扩展点，它可以合并条目、增加高亮和生成短标签。但当前三套 planner 评测路径均以 `OpticCompiler()` 的无模型方式实例化，因此 refiner 是恒等映射。当前视图的确定性来自程序化抽取与固定渲染，而不是“生成模型温度为零”。

不同视图具有各自的条目上限和画布布局，所以 144 个动作索引不意味着在任意状态上都能产生 144 张互不相同的图。例如，某个结果过滤器得到空集时，多种粒度可能渲染为相同空视图；EntityState 在状态变化很少时也可能对粒度不敏感。训练中的动作多样性应同时考察动作索引和实际编译结果，不能只用 categorical entropy 代替视图多样性。

### 2.6 视图规划器

规划器不读取完整图像历史。当前实现构造四组输入：

1. 当前文本观测经冻结的 all-MiniLM-L6-v2 编码为 384 维向量；

2. 任务目标经同一冻结编码器编码为 384 维向量；

3. 最近 8 个事件的结果分布、实体、delta、重复/连续失败和动作频率等统计被压缩为 128 维窗口摘要；

4. 最近最多 64 个事件生成 8 维全局统计，包括异常率、状态变化率、实体数、步数、最近实体哈希、连续异常、连续无变化和近期状态变化密度。

代码同时支持 legacy 与 action_frequency window-summary channel。已有 ALFWorld checkpoint 和当前 ALFRED GRPO 默认配置使用 legacy；Mind2Web 的训练与评测默认使用 action_frequency。该差异属于 checkpoint 特征契约，评测时必须与训练配置一致。

四组特征分别投影到统一维度，与可学习 CLS token 组成五 token 序列，经轻量 Transformer 编码为 \(z_t\)。随后，三层残差 MLP 和线性 action head 输出 144 维联合 logits：

$$
\ell_t=f_{\theta}(z_t)\in\mathbb{R}^{144},\qquad
\pi_\theta(a\mid z_t)=\mathrm{softmax}(\ell_t)_a.
$$

\(\tau\)、scope 和 \(\gamma\) 的诊断分布由联合 logits 按对应索引执行 log-sum-exp 得到，而不是由三个独立 head 生成。代码中保留的 entity hint head 不参与当前目标，并在监督训练和 GRPO 中冻结。虽然编码器支持可选 CLIP 图像特征，当前三套基准的默认 planner 输入均以文本观测和事件统计为主。

评测时使用：

$$
a_t^{\mathrm{view}}=\arg\max_a\pi_\theta(a\mid z_t).
$$

GRPO rollout 时从同一联合分布采样。任务 VLM 与 Phi 始终冻结，因此强化学习只改变“选择哪一种记忆视图”，不直接改变环境动作模型或事件抽取模型。

### 2.7 监督初始化与基准特定强化学习

#### 2.7.1 动作条件视图教师与监督初始化

三套路径共享动作条件 view teacher 接口。对每个离线决策状态，teacher 接收当前观测摘要、任务目标、历史事件和参考下一动作；teacher 只能给 144 个视图动作分配概率，不能生成环境动作或修改视图内容。稀疏 top-k 标签被展开并归一化为 \(q_T(\cdot\mid t)\)。

监督目标为：

$$
\mathcal{L}_{\mathrm{SFT}}
=
\mathrm{KL}\!\left(q_T(\cdot\mid t)\,\|\,\pi_\theta(\cdot\mid z_t)\right)
+\lambda_C
\sum_a\pi_\theta(a\mid z_t)\widehat C_t(a),
$$

其中 \(\widehat C_t(a)\) 是可选的轻量结构成本。ALFWorld 和 ALFRED 使用各自参考轨迹构造初始化 checkpoint；Mind2Web 使用人类专家轨迹，teacher 明确看到当前 `reference_next_action`，默认返回 top-5 软标签，再用 D1 训练脚本完成三轮监督训练。Mind2Web 默认流水线关闭 DPO，并使用 action_frequency window-summary channel。

#### 2.7.2 Grouped GRPO

ALFWorld 和 ALFRED 在监督初始化后使用 grouped GRPO。对同一任务采样 \(G\) 条轨迹，得到轨迹回报 \(R_i\)，并在组内标准化：

$$
A_i=
\begin{cases}
\dfrac{R_i-\mu_g}{\sigma_g+\varepsilon},&\sigma_g>\varepsilon;\\
0,&\text{otherwise}.
\end{cases}
$$

同一轨迹内所有视图决策共享该轨迹的 \(A_i\)。若整个 iteration 都没有非零 advantage，代码跳过优化器更新。记 rollout 时保存的策略为 \(\pi_{\mathrm{old}}\)，则概率比为：

$$
\rho_{i,t}=
\exp\!\left[
\log\pi_\theta(a_{i,t}\mid z_{i,t})
-\log\pi_{\mathrm{old}}(a_{i,t}\mid z_{i,t})
\right].
$$

当前损失为：

$$
\mathcal{L}_{\mathrm{GRPO}}
=
-\mathbb{E}_{i}\mathbb{E}_{t\in i}
\left[
\min\!\left(
\rho_{i,t}A_i,
\mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i
\right)
\right]
+\beta_{\mathrm{KL}}
\mathbb{E}_{i,t}
\left[
\mathrm{KL}\!\left(
\pi_{\mathrm{ref}}(\cdot\mid z_{i,t})
\|\pi_\theta(\cdot\mid z_{i,t})
\right)
\right]
-\beta_H\mathbb{E}_{i,t}[\mathcal H(\pi_\theta)].
$$

实现先在每条轨迹内部平均，再在轨迹之间平均，避免长轨迹因决策步更多而获得更大权重。默认 train mode 为 planner：更新 ViewPlanner 的共享 MLP 和 144 类 action head，冻结 ViewEncoder 与 entity hint head；任务 VLM、Phi、编译器和 reference policy 也保持冻结。

两个在线基准的当前实验配置并不相同：

| 配置 | ALFWorld | ALFRED |
| --- | --- | --- |
| 每轮任务组 | 8 | 8 |
| 每组轨迹数 | 16 | 16 |
| 每轮总轨迹 | 128 | 128 |
| 最大步数 | 50 | 30 |
| 轨迹回报 | terminal success | success + 0.2 × progress |
| clip \(\epsilon\) | 0.2 | 0.2 |
| reference KL 系数 | 0.2 | 0.2 |
| entropy 系数 | 0.003 | 0 |
| 学习率 | \(3\times10^{-6}\) | \(3\times10^{-6}\) |
| update epoch | 1 | 1 |

ALFWorld 只有终局二值成功奖励：

$$
R_i^{\mathrm{AW}}=\mathbb{1}[\text{task success}].
$$

ALFRED 使用环境目标条件完成比例提供稠密一些的组内信号：

$$
R_i^{\mathrm{AR}}=mathrm{success}_i+0.2\,\mathrm{progress}_i.
$$

Mind2Web 当前没有接入在线 grouped GRPO。其默认训练终点是离线专家轨迹上的 D1 监督 checkpoint；将逐步动作正确率直接当作闭环 RL reward 会改变当前评测假设，因此不在本文已实现主路径中。

### 2.8 表示错配诊断

代码库实现可选离线诊断协议。给定预测视图 \(\hat a_t=(\hat\tau_t,\hat\sigma_t,\hat\gamma_t)\)、teacher/oracle 视图 \(a_t^\star=(\tau_t^\star,\sigma_t^\star,\gamma_t^\star)\)，以及逐步任务动作是否错误的标记，可在失败决策点上按 \(\tau\rightarrow\sigma\rightarrow\gamma\) 做层级归因：

1. \(\hat\tau_t\neq\tau_t^\star\)：view-type mismatch；

2. view type 相同但 \(\hat\sigma_t\neq\sigma_t^\star\)：scope error；

3. view type 与 scope 相同但 \(\hat\gamma_t\neq\gamma_t^\star\)：granularity error。

表示错配率定义为：

$$
\mathrm{RMR}=
\frac{
\sum_{t\in\mathcal F}\mathbb{1}[\hat a_t\neq a_t^\star]
}{|\mathcal F|},
$$

其中 \(\mathcal F\) 是任务策略输出错误环境动作的决策点集合。RMR 衡量相对于给定 teacher/oracle 的一致性，不是真实因果归因，也不属于当前 GRPO reward。若实验没有逐步 oracle view 和 task-error 标注，则不应报告该指标。

### 2.9 推理开销

每个已发生事件最多触发一次 Phi 语义调用。只有 ALFRED 在存在合法可见候选时再触发一次定位调用；ALFWorld 和 Mind2Web 的当前 Phi 路径不执行 bbox 阶段。每个任务决策点触发一次轻量视图规划、一次确定性编译和一次冻结任务 VLM 调用。

规划器只汇总最近 8 个事件和最近最多 64 个事件的全局统计，其事件特征开销有界。编译器首先处理 scope 内事件，但任务相关事件补回机制会扫描完整 EventStream，因此最坏情况下编译复杂度仍为：

$$
O(|\mathcal E_{<t}|).
$$

最终图像大小受到各渲染器条目上限约束，但这不等价于严格视觉 token 对齐。代码提供基于图像宽高和 patch size 的 token 估计函数，当前实现没有证明四类视图始终处于固定预算区间；论文若比较文本记忆与光学记忆，应报告实际送入目标 VLM 的文本与视觉 token。

## 3 三个基准的实现与评测协议

### 3.1 共享组件与差异总览

| 项目 | ALFWorld | ALFRED / EB-ALFRED | Mind2Web |
| --- | --- | --- | --- |
| 交互方式 | 在线文本环境 | 在线视觉模拟器 | 离线网页轨迹回放 |
| 当前观测 | 文本 + admissible commands | RGB + 文本反馈 | 紧凑网页快照 +候选元素 |
| 写入事件流的动作 | 模型实际执行动作 | 模型实际执行动作 | 人类专家动作 |
| Phi | 单阶段文本 JSON 抽取 | 两阶段语义抽取 + 可见实体定位 | cleaned HTML 前后差分，固定六类 key |
| bbox/crop | 无 | 有效候选时可有 | 无 |
| 任务模型动作 | admissible text command | ALFRED 动作名称/参数 | `{op, ref, value}` |
| 视图动作 | 共享 144 类 | 共享 144 类 | 共享 144 类 |
| 编译器 | 确定性 shared compiler | 同左，可附图/crop | 同左 |
| 当前训练 | SFT + grouped GRPO | SFT + grouped GRPO | 动作条件教师 SFT |
| 核心评测 | 环境 task success | task success/progress | step action accuracy + 全轨全对率 |

三套路径均使用 all-MiniLM-L6-v2 文本编码器和 144 类联合 view policy。任务模型与 Phi 的具体模型路径通过启动脚本或 CLI 参数配置；它们不属于 planner checkpoint 本身。

### 3.2 ALFWorld

ALFWorld 评测在真实环境 rollout 中运行。每一步先根据当前文本观测、任务目标和 EventStream 选择视图，将编译结果编码为图像，再把当前观测、最近历史、admissible commands 与该图像交给冻结任务 VLM。模型输出被解析并 snap 到 admissible action 后执行，环境结果随后进入事件流。

发布的 GRPO launcher 默认使用 Qwen2.5-VL-7B-Instruct 作为任务 VLM、Qwen3-VL-2B-Instruct 作为文本 Phi，并把两者作为独立 vLLM 服务。planner 使用 legacy window-summary channel 以兼容已有 ALFWorld checkpoint。训练默认 100 个 iteration，每轮 \(8\times16=128\) 条轨迹；每 5 轮在 140 个 eval-in-distribution 游戏上验证。

代码支持 train、eval_in_distribution 和 eval_out_of_distribution 三个 split，也支持运行完整 split。主要指标包括环境 success rate、done rate、valid action rate、snapped action rate、parse-failed rate、分任务成功率、视图动作分布和任务 VLM prompt token 统计。由于奖励只有终局成功，group 内全成功或全失败时 advantage 为零，这是 ALFWorld grouped GRPO 的主要稀疏奖励边界。

### 3.3 Official ALFRED 与 EB-ALFRED

ALFRED 任务策略同时接收当前 RGB、当前文本观测、短期文本历史和一张编译视图。当前配置使用 Qwen2.5-VL-7B-Instruct 作为冻结任务 VLM、Qwen3.5-2B 作为两阶段 Phi，并对每个 Unity worker 使用独立 X screen。帧同步、失败反馈覆盖和 bbox 校验只属于这一适配器，不作用于 ALFWorld 或 Mind2Web。

GRPO 使用 official ALFRED train split 的 21,023 条语言标注。每轮采样 8 个任务组，每组 16 条轨迹；最大环境步数为 30，回报为 success + 0.2 × progress。每 10 个训练 iteration 在完整 EB-ALFRED 验证集上执行一次贪心评测。

当前评测使用 EmbodiedBench 的 EB-ALFRED 封装，而不是 official ALFRED leaderboard。base、common_sense 和 complex_instruction 三个子集各 50 个任务，共 150 个任务。主要指标包括 task success、task progress、reward、invalid-action ratio、parse error、worker error 和视图动作分布。

### 3.4 Mind2Web

Mind2Web 路径首先从 train、test_task、test_website 和 test_domain JSON 构建 index parquet。每个决策点由 CompactSnapshot 提供带稳定 `ref=eN` 标识的交互元素。任务模型只允许输出 CLICK、TYPE 或 SELECT：

    {"op": "CLICK|TYPE|SELECT", "ref": "eN", "value": null}

动作正确需要同时满足 op 匹配、ref 指向 gold positive candidate，以及 TYPE/SELECT 时 value 精确匹配。若 gold step 缺少 positive backend node id，代码使用 action representation 中的 role 和 target text 做受限模糊匹配。`ref` 不在当前快照元素集合中会记为 invalid_ref。

评测是 teacher-forced offline replay。无论当前预测正确与否，环境都会推进到数据集的下一步；写入 EventStream 的也是专家动作而不是模型预测。单步 reward 只是当前动作是否匹配 gold，episode success 只有在整条轨迹每一步都正确时才为 1：

$$
\mathrm{Success}_{\mathrm{episode}}
=\mathbb{1}\!\left[\sum_{t=1}^{T}\mathbb{1}[\hat a_t=a_t^\star]=T\right].
$$

因此应同时报告 action accuracy、episode-averaged action accuracy、exact episode success、parse-failed rate 和 invalid-ref rate，并分别给出 test_task、test_website 和 test_domain 结果。exact episode success 不能解释为真实浏览器中的闭环任务成功率。

Mind2Web 的当前训练流程为：将人类轨迹转换为 MemPrism reference JSONL，使用页面摘要和参考下一动作生成 top-k 视图教师标签，预处理为 canonical planner tensors，再用 `train_memcompiler_view_planner.py` 执行 D1 SFT。默认配置为 4 个训练进程、3 个 epoch、batch size 256、学习率 \(10^{-4}\)、2% validation split，并关闭 DPO。评测默认使用 action_frequency window-summary channel，最近专家轨迹只放入文本 prompt，编译视图单独作为图像输入。

### 3.5 代码入口

| 目的 | ALFWorld | ALFRED | Mind2Web |
| --- | --- | --- | --- |
| 监督数据/训练 | `run_alfworld_reference_distill_pipeline.py` + `train_memcompiler_view_planner.py` | `generate_eb_alfred_distill_records.py` + `train_memcompiler_view_planner.py` | `run_mind2web_planner_sft.sh` |
| GRPO | `train_grpo_planner_alfworld.py` | `train_grpo_planner_eb_alfred.py` | 当前未接入 |
| planner 评测 | `evaluate_memcompiler_planner_alfworld.py` | `scripts/alfred/evaluate.sh` / EB-ALFRED runner | `evaluate_memcompiler_planner_mind2web.py` |
| 文本/视图对照 | `evaluate_optical_view_vs_text_alfworld.py` | EB-ALFRED render/eval path | `evaluate_optical_view_vs_text_mind2web.py` |

上述入口共享 `agent_system/event_stream`、`agent_system/view_compiler` 和 `agent_system/view_planner`。复现实验时，planner checkpoint 的 window-summary channel、动作空间版本和文本特征维度必须与对应脚本一致；不能直接交换 legacy 与 action_frequency checkpoint。

## 4 方法边界与论文表述

当前实现支持“任务条件关系视图可以作为长时程智能体的可学习工作记忆接口”这一可检验假设，但不能仅凭代码推出更宽泛的结论。

1. DependencyChain 是基于邻近、同实体和共享 delta key 的回溯，不是真实因果发现；论文中宜称 dependency-oriented view，而不是 ground-truth causal graph。

2. Phi 的语义错误仍可能进入后续视图。ALFRED 的两阶段设计只隔离语义抽取与视觉定位，不能保证 delta 完全正确；ALFWorld 和 Mind2Web 也依赖各自文本/HTML 抽取质量。

3. 三套基准共享的是事件接口、视图动作和渲染器，不是完全相同的传感器或训练协议。ALFRED 的失败信号和 RGB 同步规则不能施加到 ALFWorld 或 Mind2Web；Mind2Web 的固定六类 delta 也不能替代具身实体状态。

4. Mind2Web 当前结果来自专家历史条件下的离线回放。它衡量单步动作预测和整轨全对率，不证明模型能在预测错误后从真实网页状态中恢复。

5. 144 类动作空间包含状态相关的等价动作，动作索引熵不等于实际视图多样性。应同时统计编译图像去重率、视图类型边缘分布和任务回报。

6. 当前证据范围是 ALFWorld、ALFRED/EB-ALFRED 与 Mind2Web。WebArena、SWE-bench Verified、OSWorld 等环境仍需要独立事件适配和实验，不能从当前实现直接外推。

7. 当前文档没有宣称固定视觉 token 优势。若论文比较文本记忆与光学记忆，应同时控制任务模型、当前观测、短期文本历史、事件范围以及实际文本/视觉 token 预算。
