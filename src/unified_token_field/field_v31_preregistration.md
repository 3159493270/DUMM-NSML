# 预注册 · 统一场 v31（20M+：v28 续训，batch 8 × 50 步）

日期：2026-12-23（运行前写定）
背景：v28 300 步 batch1 read .3317/write .33；v28.1/v29 续训 batch1 更差；v30 batch4×50 read .1083/write .2283、写回 0/40；v30 保留。
本版只改续训批大小：从 v28 三个 checkpoint 载入，续训 **50 步、batch 8**（400 样本/seed）；其余同 v30：真实 v12 K=32 4 对、Adam .002、clip 1.0、fast 每步、slow 每 25 步 + 结束；3 seeds 20262701/02/03；判据 read/write 均值>=.80 且每 seed>=.70。
边界：20M+ 4 对 toy 批大小诊断；不是完整 T2/T3/T4/T5/能力；不发布。失败照报。
