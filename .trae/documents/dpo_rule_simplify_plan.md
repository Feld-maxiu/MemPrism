# 修订 DPO pair 构造规则与代码

## 最终规则

* **偏好判定唯一条件**: AMR(a+) > AMR(a-)

* **positive 选择**: 最高 AMR，并列时 cost 更低者胜出

* **positive 阈值**: AMR(a+) >= 0.5（即 type 必须匹配）

* **cost 角色**: 仅用于 positive 并列 tiebreaker，不参与偏好方向判定

***

## 变更一：文档 MemCompiler\_V3.md

### 1. Step C 末尾（第 248 行附近）

**原文**:

> 构造 DPO pair 时,偏好判定以 AMR 为主,成本为辅:仅当两个候选均达到可接受阈值(即 AMR >= 0.25)且 AMR 相同时,才允许 cost 决定偏好(AMR(a+)=AMR(a-)>=0.25 时可因成本更低而选择 positive);若其中任一候选 AMR 低于阈值,则以高 AMR 为 positive,低 AMR 候选即使成本占优亦不得被选为 preferred。

**改为**:

> 构造 DPO pair 时,偏好判定仅以 AMR 为准:当且仅当 AMR(a+) > AMR(a-) 时,a+ 方可作为 preferred。positive 先从达到阈值(AMR >= 0.5,即 action type 匹配)的候选中按最高 AMR 选择,AMR 相同时则以成本更低者优先。cost 仅用于正样本并列时的 tiebreaker,不参与偏好方向的判定。

### 2. D1 段落（约第 271 行）

**原文**:

> 高保真视觉 token 成本只在 Step C 的 K=12 候选验证中计算,用于 AMR 相同或接近时的偏好判定。

**改为**:

> 高保真视觉 token 成本只在 Step C 的 K=12 候选验证中计算,用于 positive 并列时以 cost 做 tiebreaker。

***

## 变更二：代码 build\_step\_d2\_pairs\_alfworld.py

### 1. choose\_positive() 不变

已实现"AMR 降序 → cost 升序"。

### 2. is\_better() 简化为纯 AMR 比较

**原文**:

```python
def is_better(plus, minus, margin):
    if plus["action_index"] == minus["action_index"]:
        return False
    if plus["amr"] > minus["amr"]:
        return plus["score"] - minus["score"] >= margin
    if plus["amr"] == minus["amr"] and plus["amr"] >= 0.25:
        if plus["cost_norm"] < minus["cost_norm"]:
            return plus["score"] - minus["score"] >= margin
    return False
```

**改为**:

```python
def is_better(plus, minus, margin):
    if plus["action_index"] == minus["action_index"]:
        return False
    return plus["amr"] > minus["amr"] and plus["score"] - minus["score"] >= margin
```

### 3. positive 选择时加 >=0.5 阈值

在选 positive 之前过滤：

```python
eligible = [x for x in raw_scores if x["amr"] >= 0.5]
if not eligible:
    # 无合法 positive，跳过该 state 的 pair 生成
    continue
plus = choose_positive(eligible)
```

***

## 变更三：代码 candidate\_verification.py 中的 select\_positive

### select\_positive() 不变

已符合"AMR 降序 → cost 升序"。阈值过滤在调用侧完成。

***

## 实施步骤

1. 修改 MemCompiler\_V3.md 第 248 行和 271 行
2. 修改 build\_step\_d2\_pairs\_alfworld.py: is\_better() 简化 + positive 阈值过滤
3. 编译检查

