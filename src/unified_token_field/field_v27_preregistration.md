# 预注册 · 统一场 v27（数学原子加法：数字相位特征 + MLP）

日期：2026-12-23（运行前写定）
背景：v16–v26 的习得 embedding/one-hot/MLP/GRU/注意力/双线性均为负；v26 保留。
本版只换**数字输入表示**：`FieldFourierAddMLP` 从 flat 场位置 0、2 取数字 a,b，使用**固定 5 阶相位特征** `[sin(2πka/10), cos(2πka/10)]_{k=1..5}` 与 b 的同样特征拼接（20 维）→ 2 层 MLP（hidden 256）→ 10 类结果；无学习 embedding/GRU/注意力；同 v26 数据/90 train/10 fixed random holdout（seed 20262600）/3 seeds 20262301-03/3000 步/batch 32/Adam .002/clip 1.0；随机基线 .1。
判据：holdout acc 均值 >=.80 且每 seed >=.70；无 NaN。
边界：一位加法 mod10 toy；固定相位特征是强结构偏置，不是完整数学/能力；不发布。失败照报。
