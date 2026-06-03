# Retry 机制 + Phi prompt 添加 move/take 示例

## 目标

1. 当策略模型输出不在 admissible 列表中的动作时，让模型重试（附带 admissible 列表），而非直接 snap 到 fallback
2. 在 phi annotator 的 prompt 中添加 `move` 和 `take` 的提取示例，使模型能正确从这类复杂动作的 result 中提取 delta

## 修改文件 1：`agent_system/event_stream/annotator.py`

### 步骤 1a：增加 move 和 take 的提取示例

**位置**：`_build_model_prompt()` 方法，第 697-702 行

当前 Examples 部分：

```
"- action='go to drawer 1', result='...' -> ..."
"- action='open cabinet 1', result='...' -> ..."
"- action='put mug in cabinet 1', result='...' -> ..."
"- action='look at drawer 1', result='...' -> ..."
"- action='NoOp', result='done' -> ..."
```

新增两条示例（放在 `look at` 和 `NoOp` 之间）：

```
"- action='take toiletpaper from drawer 2', result='You take the toiletpaper from the drawer 2.' -> {\"entity\":\"toiletpaper\",\"act_type\":\"take\",\"delta_s\":[{\"key\":\"held_object\",\"new_value\":\"toiletpaper\"},{\"key\":\"toiletpaper\",\"new_value\":\"removed from drawer 2\"}]}"
"- action='move toiletpaper 3 to drawer 2', result='You move the toiletpaper 3 to the drawer 2.' -> {\"entity\":\"toiletpaper 3\",\"act_type\":\"move\",\"delta_s\":[{\"key\":\"held_object\",\"new_value\":\"(none)\"},{\"key\":\"toiletpaper 3\",\"new_value\":\"inside drawer 2\"}]}"
```

**设计考量**：

* `take X from Y` → `held_object=X`, `X=removed from Y`（拾起后手上多了东西，物品位置变了）

* `move X to Y` → `held_object=none`, `X=inside Y`（放下后手上空了，物品到了新位置）

* 两个示例覆盖了 pick\_and\_place 类任务最常见的 delta 模式

* 现有的 `put` 示例已经展示了 `held_object -> (none)` 模式，`move` 示例可以复用同一个 key

## 修改文件 2：`scripts/evaluate_memcompiler_planner_alfworld.py`

### 步骤 2a：在 `run_policy()` 中添加 retry 逻辑

**位置**：`run_policy()` 内部函数，第 527-537 行

**当前逻辑**：

```python
result = client.chat(...)
response = choices[0].get("message", {}).get("content", "") if choices else ""
parsed = parse_prediction(response)
parse_failed = parsed is None
raw_action = parsed.get("action") if parsed else choose_fallback_action(admissible)
action = snap_to_admissible(raw_action, admissible)
```

**改为**：在第 537 行 `snap_to_admissible` 之后，检测是否被 snap 了，如果被 snap 则重试：

```python
action = snap_to_admissible(raw_action, admissible)
snapped = action.lower() != str(raw_action).strip().lower()

# retry logic: if action was snapped (model output not in admissible), ask model to retry
MAX_RETRIES = 2
retry_count = 0
while snapped and retry_count < MAX_RETRIES and not parse_failed:
    retry_count += 1
    admissible_list = ", ".join(admissible)
    retry_message = (
        f"Your previous action '{raw_action}' is not in the admissible actions list.\n"
        f"The admissible actions are: [{admissible_list}].\n"
        f"Please choose exactly one action from this list and output it within <action></action> tags."
    )
    retry_result = client.chat(
        [
            {"role": "user", "content": content},
            {"role": "assistant", "content": response},
            {"role": "user", "content": retry_message},
        ],
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
    )
    retry_choices = retry_result.get("choices", [])
    retry_response = retry_choices[0].get("message", {}).get("content", "") if retry_choices else ""
    retry_parsed = parse_prediction(retry_response)
    if retry_parsed is None:
        # retry failed to parse, keep original snapped action
        break
    retry_raw = retry_parsed.get("action", "")
    retry_action = snap_to_admissible(retry_raw, admissible)
    retry_snapped = retry_action.lower() != str(retry_raw).strip().lower()
    if not retry_snapped:
        raw_action = retry_raw
        action = retry_action
        snapped = False
        response = retry_response
        parse_failed = False
    # if still snapped, loop for another retry
```

**设计考量**：

* 最多重试 2 次，避免死循环

* 重试消息中明确给出 admissible 列表，模型可以直接选

* 使用多轮对话：`[user, assistant, user]` 保留上下文

* 重试成功后更新 `raw_action`、`action`、`snapped`、`response`

* 不会影响 final fallback 到 `look` 的兜底行为

<br />

***

## 验证

### annotator prompt 验证

```bash
cd /home/Administrator/memcompiler && python -c "
from agent_system.event_stream.annotator import EventAnnotator
print('annotator OK')
"
```

### retry 逻辑验证

```bash
cd /home/Administrator/memcompiler && python -c "
from scripts.evaluate_memcompiler_planner_alfworld import build_view_prompt
p = build_view_prompt('test goal', 'test obs', ['go to drawer 1', 'look'], 3)
assert 'Do not invent' in p
print('prompt OK')
"
```

### 集成验证

运行实际评估脚本，观察：

* 被 snap 的动作是否有 retry 日志

* phi 的 invalid 样本是否减少

