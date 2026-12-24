# 环境反馈课程 · Plan v0（历史 / 已停止加码）

> **历史计划，不是当前方向**：颜色/位置沙盒线已停止（用户 2026-12-24：场必须是有真实规律规则的场；不再往颜色/位置游戏加 head）。本文件只保留负结果与旧探针；**不要按“第一轮要做/下一步”继续**；当前见 `real_rule_field_plan.md` 与 `README.md` 顶部方向红线。

日期：2026-12-24
目标：把课程变成**沙盒环境**，让小家伙通过动作→观测变化→奖励/预测误差学相元；不用颜色/位置/数量/声调/字义的标签替代反馈。

## 总原则
- 统一场/同一个 v10 + 同一个记忆；多个环境**层内并行**，共享权重和场，不是各训一个头。
- 先修层按顺序：**L0 自我/物体** → **L1 单因子** → **L2 组合** → **L3 统合沙盒**。
- 一步一脚印 = 先修层 gates；不是原子排队。
- 奖励只来自任务结果；标签/潜变量只给评测探针，不进模型。
- 旧结果保留；不发布、不吹、不加 7 族标签头。

## L0：自我/物体
- 环境 A `self_action`：agent 自己的动作直接改变观测；学“这个变化是我造成的”。
- 环境 B `object_permanence`：物体被挡住再出现；学“它还在”。
- 探针：动作→观测的可预测性；遮挡前后同一物体 token 稳定。

## L1：单因子并行（先做两个）
- 环境 C `color_sandbox`：颜色只通过“选对/拿对”的反馈出现；无颜色标签。
- 环境 D `position_sandbox`：位置只通过“走到/碰到”的反馈出现；无坐标标签。
- 两个环境轮换 batch，共享场；旧环境回放。
- 探针：只改变一个潜变量，场 token 是否跟着变；随机干扰/换位置后还能不能做对。

## L2 / L3（暂缓，不抢跑）
- L2：同/不同、invariance（字体/大小/位置/音色/噪声）、两因素组合。
- L3：语言指称/造句/填词/说话 + 数字/算符 + 沙盒统合。

## 解锁判据
- 单环境探针 ≥ 0.80，且 held-out 组合不崩；
- 旧环境回放不遗忘；
- 失败就停在当前层，记录负结果，不跳层。

## 当前状态（2026-12-24）
- `env_atom_mini.py` 5×5 环境烟测（随机策略 1/20 成功，avg -0.0505）。
- L0 `sandbox_l0_envs.py`：`SelfActionEnv` + `ObjectPermanenceEnv` 烟测完成；self_effect 0.8162；20 局中 9 局看到遮挡窗口；random success 0/20。**未接模型、未训练**。
- L1 `sandbox_l1_envs.py`：`ColorSandboxEnv` + `PositionSandboxEnv` 烟测完成；random success 3/20 与 12/20；raw 48×40×3，标签只在 info。**未接模型、未训练**。
- `sandbox_shared_field.py`：**同一个 patch encoder + 同一个 field + 一个 policy**，颜色/位置两个 env 的 obs 都走同一模型；forward smoke 通过：color field `[1,30,48]`/policy `[1,5]`，position field `[1,30,48]`/policy `[1,4]`（动作 mask）。**未训练，policy 未学；这是 shared-field 接口原型，不是 v10，也不是完整 v5。**
- `sandbox_shared_field_rl.py`：同一 shared field/policy，color/position 交替 300 episodes/env，REINFORCE+value baseline；**负结果**：final eval color `0/20`，position `1/20`（mean reward -0.4 / -0.331）；train last-50 return color -0.409，position +0.1018。
- `sandbox_rl_ablation.py` 固定评测（eval seeds color=20260707, pos=20260708；20 局）：
  - random：color `0/20`（mean -0.2825，4.25 步），position `11/20`（0.55，+0.297）
  - shared：color `0/20` **动作全是 2（左）**，position `1/20` **也全是 2**；训练 tail color -0.409 / position +0.1018
  - color_only：color `0/20` **动作全是 4（立刻 pick）**，position `1/20`；训练 tail -0.2704
  - position_only：position `2/20`（动作 1:84、2:643），color `0/20`；训练 tail +0.2926
  - **结论：所有训练策略都塌了；不是并行害了单环境，两个单环境也学不出来。**
- 诊断（下一步先修环境再重跑）：
  1. **颜色环境的错 pick 立刻 done**：策略学会“立刻 pick”后一局 1 步结束，永远没有探索到移动/看颜色；这是环境终止条件的问题，不是模型学不会。
  2. 位置训练 tail 为正但 eval 差：随机游走本来 55% 到目标；确定性策略反复撞左墙；300 局 REINFORCE 方差大、无跨步 field state，先别加模型。
  3. 每次评测动作分布都要记录，防“训练 return 高 = 学会”。

## 第一轮要做（已改为下一步）
1. 修 `ColorSandboxEnv`：错 pick 不再立刻 done（给 -0.25、继续走），看策略是否能学移动/选择；改后重跑同协议，并保留旧负结果。
2. 位置先做单环境短对照；给 field 加跨步 recurrent state 之前，先确认是任务/终止条件还是学习算法的问题。
3. 统一 eval seeds/随机基线；失败记录保留；不发布、不加标签头、不吹。

> 2026-12-24 用户定义：**相元 = 具有真实规律规则的场下（感知+接触+反馈）的总结**。颜色/位置游戏线停止加码；新计划见 `real_rule_field_plan.md`。
