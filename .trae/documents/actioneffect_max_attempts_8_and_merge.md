# ActionEffect Renderer: 最多显示 8 个 attempt + 相同 outcome 合并

## 目标

1. 将每组的 attempt 渲染上限从 4 改为 8，使 coarse(4)、medium(6)、fine(8) 各粒度都能展示完整信息
2. 合并连续的 outcome 相同的 attempt，使排版更紧凑

## 修改文件

`/home/Administrator/memcompiler/agent_system/view_compiler/renderers/action_outcome_renderer.py`

---

## 步骤 1：将 recent_attempts 上限从 4 改为 8

**位置**：第 144 行

**当前代码**：
```python
recent_attempts = attempts[-4:] if attempts else []
```

**改为**：
```python
recent_attempts = attempts[-8:] if attempts else []
```

**不会越界**：Python 切片 `[-8:]` 在列表长度不足 8 时只会返回实际存在的元素，不会抛异常。
例如 `[1,2,3][-8:]` 返回 `[1,2,3]`，而不是报错。

这样 coarse 的 4 个 attempt 全展示，medium 的 6 个全展示，fine 最多展示最近 8 个。

---

## 步骤 2：添加 `_merge_consecutive_attempts` 方法

在 `_attempt_text` 方法之前添加一个新方法，将连续的相同 outcome 的 attempt 合并。

合并逻辑：
- 遍历 attempt 列表，将连续的 outcome label 相同的 attempt 归为一组
- 只合并 `no_observed_change`、`unproductive_repeat`、`exception` 类型的 attempt（这些类型细节一致，合并无损信息）
- `state_change` 类型的每个 attempt 可能有不同的 effect，保持独立不合并
- 合并后的元素包含范围信息（attempt 编号范围、step 范围、重复次数）

```python
def _merge_consecutive_attempts(self, attempts: List[Dict]) -> List[Dict]:
    if not attempts:
        return []

    mergeable_outcomes = {"no_observed_change", "unproductive_repeat", "exception"}

    merged = []
    current_group = [attempts[0]]

    for attempt in attempts[1:]:
        cur_label = outcome_label(current_group[-1].get("outcome", ""), current_group[-1].get("tags", []))
        new_label = outcome_label(attempt.get("outcome", ""), attempt.get("tags", []))

        if cur_label == new_label and cur_label in mergeable_outcomes:
            current_group.append(attempt)
        else:
            merged.append({"group": current_group, "merged": len(current_group) > 1})
            current_group = [attempt]

    merged.append({"group": current_group, "merged": len(current_group) > 1})
    return merged
```

---

## 步骤 3：修改 `_attempt_text` 支持合并显示

合并组显示 step 时，step 文本已经由步骤 4 中的 `_step_text` 预处理好（如 `steps 5-9` 或 `steps 4, 10 and 12`），直接使用即可。

```python
def _attempt_text(self, attempt: Dict[str, Any]) -> str:
    merged_count = attempt.get("_merged_count", 0)
    attempt_no = attempt.get("attempt", "?")
    effects = attempt.get("effects") or []
    outcome = outcome_label(attempt.get("outcome", ""), attempt.get("tags", []))

    if merged_count > 1:
        step_text = attempt.get("_step_text", "")
        attempt_prefix = f"attempts {attempt_no}"
    else:
        step = attempt.get("step", "?")
        step_text = f"step {display_step_label(step)}"
        attempt_prefix = f"attempt {attempt_no}"

    if outcome == "exception":
        suffix = f" (x{merged_count})" if merged_count > 1 else ""
        return f"{attempt_prefix} ({step_text}) -> exception{suffix}"
    if outcome in {"no_observed_change", "unproductive_repeat"}:
        suffix = f" (x{merged_count})" if merged_count > 1 else ""
        return f"{attempt_prefix} ({step_text}) -> no_observed_change{suffix}"

    effect_bits = [self._effect_text(effect) for effect in effects if effect]
    if effect_bits:
        return f"{attempt_prefix} ({step_text}) -> state_change: " + "; ".join(effect_bits)
    return f"{attempt_prefix} ({step_text}) -> state_change"
```

---

## 步骤 4：添加 `_format_step_range` 静态方法 + 修改 `render` 中的 attempt 循环

### 4a：添加 `_format_step_range` 静态方法

用于智能格式化 step 列表：连续的用范围（`5-9`），离散的用枚举（`4, 10 and 12`）。

```python
@staticmethod
def _format_step_range(steps: List[int]) -> str:
    """Format a list of 0-based steps into a human-readable range string.

    Consecutive steps -> "5-9", scattered steps -> "4, 10 and 12".
    All values are converted to 1-based display labels.
    """
    labels = [display_step_label(s) for s in steps]
    if len(labels) == 0:
        return ""
    if len(labels) == 1:
        return labels[0]
    # check if consecutive
    consecutive = all(
        int(steps[i]) + 1 == int(steps[i + 1]) for i in range(len(steps) - 1)
    )
    if consecutive:
        return f"{labels[0]}-{labels[-1]}"
    # scattered: use comma + "and"
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return ", ".join(labels[:-1]) + f" and {labels[-1]}"
```

### 4b：修改 `render` 方法中的 attempt 处理循环

**位置**：第 144-149 行

```python
recent_attempts = attempts[-8:] if attempts else []
if recent_attempts:
    merged_groups = self._merge_consecutive_attempts(recent_attempts)
    for mg in merged_groups:
        group = mg["group"]
        if mg["merged"] and len(group) > 1:
            step_list = [a["step"] for a in group]
            representative = {
                "attempt": f"{group[0]['attempt']}-{group[-1]['attempt']}",
                "step": group[-1]["step"],
                "outcome": group[-1]["outcome"],
                "effects": group[-1].get("effects", []),
                "tags": group[-1].get("tags", []),
                "_merged_count": len(group),
                "_step_text": f"steps {self._format_step_range(step_list)}",
            }
            attempt_lines = wrap_text(measure, self._attempt_text(representative), body_font, body_w)
        else:
            attempt_lines = wrap_text(measure, self._attempt_text(group[0]), body_font, body_w)
        attempt_layouts.append(attempt_lines)
        card_h += wrapped_text_height(measure, attempt_lines, body_font, pad=3) + 4
```

---

## 合并效果可视化示例

### 示例 1：连续 no_observed_change 后紧跟 state_change

**合并前**（6 行）：
```
pick + mug
  attempt 1 (step 5) -> no_observed_change
  attempt 2 (step 6) -> no_observed_change
  attempt 3 (step 7) -> no_observed_change
  attempt 4 (step 8) -> no_observed_change
  attempt 5 (step 9) -> no_observed_change
  attempt 6 (step 10) -> state_change: mug.held_state -> true
```

**合并后**（2 行）：
```
pick + mug
  attempts 1-5 (steps 5-9) -> no_observed_change (x5)
  attempt 6 (step 10) -> state_change: mug.held_state -> true
```

### 示例 2：no_observed_change 和 state_change 交替出现

**合并前**（6 行）：
```
open + drawer 1
  attempt 1 (step 3) -> no_observed_change
  attempt 2 (step 5) -> no_observed_change
  attempt 3 (step 7) -> state_change: drawer 1.open -> true
  attempt 4 (step 9) -> no_observed_change
  attempt 5 (step 11) -> no_observed_change
  attempt 6 (step 13) -> state_change: drawer 1.open -> false
```

**合并后**（4 行）：
```
open + drawer 1
  attempts 1-2 (steps 3 and 5) -> no_observed_change (x2)
  attempt 3 (step 7) -> state_change: drawer 1.open -> true
  attempts 4-5 (steps 9 and 11) -> no_observed_change (x2)
  attempt 6 (step 13) -> state_change: drawer 1.open -> false
```

注：step 3 和 5 不连续（相差 2），所以是 `steps 3 and 5` 而不是 `steps 3-5`

### 示例 3：连续 exception 后成功

**合并前**（5 行）：
```
go + cabinet 1
  attempt 1 (step 4) -> exception
  attempt 2 (step 10) -> exception
  attempt 3 (step 12) -> exception
  attempt 4 (step 15) -> state_change: agent.location -> cabinet 1
  attempt 5 (step 18) -> state_change: cabinet 1.open -> true
```

**合并后**（4 行）：
```
go + cabinet 1
  attempts 1-3 (steps 4, 10 and 12) -> exception (x3)
  attempt 4 (step 15) -> state_change: agent.location -> cabinet 1
  attempt 5 (step 18) -> state_change: cabinet 1.open -> true
```

### 示例 4：全部 state_change（不合并）

**合并前后一致**（3 行）：
```
clean + countertop 1
  attempt 1 (step 2) -> state_change: countertop 1.state -> clean
  attempt 2 (step 5) -> state_change: cloth.location -> countertop 1
  attempt 3 (step 8) -> state_change: agent.held_state -> cloth
```

### 示例 5：连续 exception（step 也连续，纯连续场景）

**合并前**（4 行）：
```
go + drawer 1
  attempt 1 (step 3) -> exception
  attempt 2 (step 4) -> exception
  attempt 3 (step 5) -> exception
  attempt 4 (step 6) -> state_change: agent.location -> drawer 1
```

**合并后**（2 行）：
```
go + drawer 1
  attempts 1-3 (steps 3-5) -> exception (x3)
  attempt 4 (step 6) -> state_change: agent.location -> drawer 1
```

---

## 验证

```bash
cd /home/Administrator/memcompiler && python -c "from agent_system.view_compiler.renderers.action_outcome_renderer import ActionEffectRenderer; print('OK')"
```