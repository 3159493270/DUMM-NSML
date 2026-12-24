# 预注册 · 统一场 v24（数学原子加法：one-hot 操作数 + MLP）

日期：2026-12-23（运行前写定）
背景：v16–v23 多种 embedding/主干都是 train≈1、随机 holdout≈0（v19 为 .65）；v23 连 train 都低；v23 保留。
本版只换**操作数表示**：`FieldOneHotAddMLP` 从 flat 场的位置 0、2 取数字 token（token_id - OFFSET.xiangyuan 得到 0..9），转成**固定 one-hot 10 维**拼接成 20 维 → 2 层 MLP（hidden 256）→ 10 类结果；无学习 embedding/GRU/注意力；数据/80 train/20 fixed random holdout（seed 20262400）/3 seeds 20262301-03/3000 步/batch 32/Adam .002/clip 1.0 同 v22；随机基线 .1。
判据：holdout acc 均值 >=.80 且每 seed >=.70；无 NaN。
边界：一位加法 mod10 toy；固定 one-hot 是强结构偏置，不是完整数学/能力；不发布。失败照报。
