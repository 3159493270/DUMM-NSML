# 预注册 · 统一场 v19（数学原子加法：操作数 embedding 相加 + MLP）

日期：2026-12-23（运行前写定）
背景：v16–v18（GRU/注意力/拼接式操作数 MLP）全部 train 1.0、随机 holdout 0；v18 结果保留。
本版只换取数方式：`FieldOperandSumMLP` 读取同一 flat 场位置 0、2 的操作数，**把两个 embedding 相加**（而不是拼接），再经 2 层 MLP（hidden 256）输出词表；token+modality+position；无 GRU/注意力；其余同 v18：数学原子数字 0..9、+、=；`a + b =` → `(a+b) mod 10`；80 train/20 fixed random holdout（seed 20262400）；3 seeds 20262301/02/03；3000 步；batch 32；Adam .002；clip 1.0；随机基线 .1。
判据：holdout acc 均值 >=.80 且每 seed >=.70；无 NaN。
边界：一位加法 mod10 toy；操作数相加是结构偏置，不是完整数学/能力；不发布。失败照报。
