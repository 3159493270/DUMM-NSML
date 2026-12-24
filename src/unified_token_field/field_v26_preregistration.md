# 预注册 · 统一场 v26（数学原子加法：90/10 数据量诊断，不宣称解决）

日期：2026-12-23（运行前写定）
背景：v16–v24 的 80/20 split 全部 train 1.0、holdout 0–.65；v24 保留。
本版只改数据量：同一 `a+b=` → `(a+b)%10` 数学原子任务；同一 `FieldOneHotAddMLP`（固定 one-hot 20 维 → 2 层 MLP，73,738 参数）；同一 3 seeds 20262301-03、3000 步、batch 32、Adam .002、clip 1.0；改为 **90 train / 10 fixed random holdout**（seed 20262600）；随机基线 .1。
判据：holdout acc 均值 >=.80 且每 seed >=.70；无 NaN。
边界：90/10 的数据量诊断，不是完整数学/不是已解决加法；不发布。失败照报。
