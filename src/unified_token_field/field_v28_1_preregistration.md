# 预注册 · 统一场 v28.1（20M+ 模型续训 200 步）

日期：2026-12-23（运行前写定）
背景：v28（DynamicGeneralReadModel d=1600，34,539,776 参数）在真实 v12 K=32 4 对任务上训练 300 步 batch1：read 均值 .3317 / write .33，seed2/3 训练 loss 末尾仍 5.93/4.19，passed=false；v28 保留。
本版只续训：从 v28 的 3 个 seed checkpoint 开始，再训练 **200 步**（batch 1、Adam .002、clip 1.0、fast 每步、slow 每 100 步 + 结束），其余数据/episode/评测/写回同 v28；3 seeds 20262701/02/03。
判据：read/write 均值 >=.80 且每 seed >=.70；无 NaN；写回 40；state_dict 重载。
边界：20M+ 真实 4 对 toy 续训；不是完整 T2/T3/T4/T5/能力/整车；不发布。失败照报。
