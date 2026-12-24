# Shared-field RL smoke · prereg (2026-12-24)

## Question
同一套 shared field + 一个 policy，仅在环境奖励（无标签）下，能不能在
color/position 两个 5×5 沙盒里比随机策略更好？只是 smoke，不是 L1 结案。

## 模型
- `SharedFieldAgent`（`sandbox_shared_field.py`）：48×40×3 -> 6×5 patches(8×8) -> 30 tokens -> GRU(d=48) -> policy(5)/value(1)。
- 颜色环境用 5 动作；位置环境 mask 掉 pick，只留 4 动作。
- 同一个模型、同一个 field、同一个 policy；颜色/位置交替训。
- **不使用 info 里的 target/pos/color 标签**；`info["success"]` 只用于评测。

## 训练
- 算法：REINFORCE + value baseline；gamma=0.99；entropy 0.01；lr=1e-3。
- 每个环境 300 episodes，交替（color, position, color, position...），max 40 steps。
- seed=20260705；CPU；两组独立 eval env（seed 不同）。
- 训练环境只用 raw obs、action、reward、done；不看 info。

## 评测
- 每 50 个训练 episode，各环境 greedy 20 局；
- 记录 success rate、mean reward、动作分布；
- 初始和目标：不看“必须过”，只记录是否有学习迹象；失败/负结果保留。

## 不做
- 不加标签头；不把 info 喂进模型；不发布、不吹、不称 L1；不把 shared-field smoke 说成 v5 全量。
