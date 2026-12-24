# 预注册 · 统一场 v18（数学原子加法 mod 10：操作数位置读 + MLP 主干）

日期：2026-12-23（运行前写定）
背景：v16–v17 的 GRU/注意力都是 train≈1、随机 holdout≈0；v17 结果保留。
本版只换**读/主干**：`FieldOperandMLP` 从同一 flat 场的 token 读取位置 0 和 2 的两个操作数 embedding（token+modality+position），拼成 2d 向量，经 2 层 MLP（hidden 256）输出词表；不使用 GRU/注意力；其余数据/划分/训练与 v17 相同：数学原子数字 0..9、+、=；`a + b =` → `(a+b) mod 10`；80 train/20 fixed random holdout（seed 20262400）；3 seeds 20262301/02/03；3000 步；batch 32；Adam .002；clip 1.0；随机基线 .1。
判据：holdout acc 均值 >=.80 且每 seed >=.70；无 NaN。
边界：一位加法 mod10 toy；位置特化的操作数读取，不是通用统一场读/完整数学/能力；不发布。失败照报。
