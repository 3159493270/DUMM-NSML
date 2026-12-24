# 预注册 · 统一场 v29（20M+ 续训前清零 fast/slow）

日期：2026-12-23（运行前写定）
背景：v28 300 步后 read .3317/write .33；v28.1 续训 200 步反而降到 read .2117/write .1883，且续训起始 loss 44–79，怀疑载入的 fast/slow 状态干扰；v28/v28.1 保留。
本版：从 v28 三个 seed checkpoint 载入，**把 fast、slow 清零**，再续训 200 步（batch1、Adam .002、clip 1.0、fast 每步、slow 每 100 步 + 结束）；数据/评测/写回同 v28.1；3 seeds 20262701/02/03；判据 read/write 均值>=.80 且每 seed>=.70；无 NaN。
边界：20M+ 真实视频/音轨 4 对 toy 续训诊断；不是完整 T2/T3/T4/T5/能力；不发布。失败照报。
