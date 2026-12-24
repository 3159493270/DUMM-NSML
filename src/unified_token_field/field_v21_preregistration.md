# 预注册 · 统一场 v21（数学原子加法：carry 预测回灌 ones 头）

日期：2026-12-23（运行前写定）
背景：v20 的 carry 头 holdout .9167，但 ones .65、joint .65；说明进位头没帮到个位。v20 结果保留。
本版只改连接：`FieldOperandCarryThenOnesMLP` 先由操作数相加特征产生 carry 概率（2 类 softmax），再把 `[z, carry_prob]` 喂给 ones 头（10 类）；训练时端到端 loss=CE(carry)+CE(ones)；其余同 v20：同一 80/20 随机 holdout（seed 20262400）、3 seeds 20262301/02/03、3000 步、batch 32、Adam .002、clip 1.0；随机基线 joint .05。
判据：joint holdout 均值 >=.80 且每 seed >=.70；无 NaN。
边界：一位加法 toy 的两阶段进位回灌；不是完整数学/能力；不发布。失败照报。
