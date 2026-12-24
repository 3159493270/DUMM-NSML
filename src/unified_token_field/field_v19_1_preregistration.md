# 预注册 · 统一场 v19.1（数学原子加法：共享操作数 embedding 相加，无位置项）

日期：2026-12-23（运行前写定）
背景：v19 的相加结构把 holdout 从 0 拉到 .65，仍未过 .80/.70；v19 结果保留。
本版只改操作数读取：`FieldOperandSharedSumMLP` 用**共享 token+modality embedding**（操作数不叠加位置项），把位置 0、2 的 embedding 相加 → 2 层 MLP（hidden 256）→ 词表；其余同 v19：数学原子数字 0..9、+、=；`a+b=` → `(a+b) mod 10`；80 train/20 fixed random holdout（seed 20262400）；3 seeds 20262301/02/03；5000 步；batch 32；Adam .002；clip 1.0；随机基线 .1。
判据：holdout acc 均值 >=.80 且每 seed >=.70；无 NaN。
边界：一位加法 mod10 toy；不是完整数学/能力；不发布。失败照报。
