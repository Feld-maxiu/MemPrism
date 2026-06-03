# Plan: 让评估脚本跑满整个 split

## 目标

把当前的评估脚本改为在整个测试集上运行，而不只是默认的 16 个 env（第一个 batch）。

## 根因

当前 `run_eval_with_vllm.sh` 里这条命令：

```bash
python scripts/evaluate_memcompiler_planner_alfworld.py \
    --planner-checkpoint "$PLANNER_CKPT" \
    --split eval_in_distribution \
    --max-steps 50 \
    ...
```

* `--split eval_in_distribution` 选了 eval split

* 但没有传 `--run-full-split`

评估脚本默认取 `start_game_index=0`，只跑第一个 batch（`env_num=16` 个游戏）。只有加了 `--run-full-split` 才会遍历 split 里所有游戏。

## 改动

只需在 `run_eval_with_vllm.sh` 的 python 调用中加一行：

```bash
--run-full-split
```

## 涉及文件

| 文件                                        | 改动                    |
| ----------------------------------------- | --------------------- |
| `scripts/run_eval_with_vllm.sh` 第 56-67 行 | 追加 `--run-full-split` |

