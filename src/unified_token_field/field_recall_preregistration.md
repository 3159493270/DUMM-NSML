# 预注册 · 统一场配对回忆（atom recall）v0

日期：2026-12-23（运行前写定）
目的：在**一个 flat 统一 token 场**上做第一次**训练/验证**（不是随机 smoke，不是 8-token 页表）。
模型：`FieldModel`（共享 token embedding + modality embedding + 1 层 GRU，d=48； vocab=1792；7 模态）。
词元：8 个数学原子 key（`math.symbol.0..7`，token id 1536+0..7）+ 8 个数学原子 value（`math.operator.00..07`，token id 1536+10..17）；查询标记 `?` 用 text 原子（token id 63）。

## 任务
每个 episode：随机取 4 个不同 key，各配一个随机 value（8 个 value 中随机，允许重复）；序列：
`k1 v1 k2 v2 k3 v3 k4 v4 ? kq`
模型在最后一个位置预测 `kq` 对应的 value token（1536+10..17）。4 个 pair 均在同一个 flat 场里，无页表、无分模态库、无文字 caption。

## 训练/评测
- seeds：3 个（20261231 / 20261232 / 20261233）
- 每 seed：800 步；batch 32；Adam lr=0.002；梯度裁剪 1.0；每步重采 episode。
- 评测：固定 200 个正常 episode；另固定 200 个 wrong-cue episode：把查询 key 换成一个不同 key，目标改为新 key 的 value（检验是否跟 cue 读，而不是背固定映射）。
- 随机基线：8 个 value 等概率 → **0.125**。
- 通过判据（预注册）：3 seed 正常准确率均值 **>= 0.50**，且每 seed **>= 0.30**；wrong-cue 准确率另外报告，不设通过线。
- 失败照报；不得把随机 smoke 改称能力；不得发布。

## 边界
只证明“同一个 flat 场 + 一个模型能做合成配对回忆训练”；不是完整 T2/T3/T4/T5，不是统一场完整架构，不是 20M/6.8M，不是汽车；不发布。
