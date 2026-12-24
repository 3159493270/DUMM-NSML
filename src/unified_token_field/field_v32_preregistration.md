# 预注册 · 统一场 v32（20M+：v28 续训，禁用 fast/slow 更新，batch8×50）

日期：2026-12-23（运行前写定）
背景：v28 300 步 batch1 read .3317/write .33；v28.1/v29/v30/v31 续训均失败；v31 保留。
本版只改动态突触更新：从 v28 三个 checkpoint 载入，**不调用 fast_update / slow_replay**（fast、slow 保持 0），续训 **50 步、batch 8**；其余同 v31：真实 v12 K=32 4 对、Adam .002、clip 1.0、3 seeds 20262701/02/03；判据 read/write 均值>=.80 且每 seed>=.70。
边界：20M+ 4 对 toy 的 fast/slow 消融诊断；不是完整 T2/T3/T4/T5/能力；不发布。失败照报。
