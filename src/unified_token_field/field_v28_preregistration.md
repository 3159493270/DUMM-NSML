# 预注册 · 统一场 v28（真实视频/音轨 4 对，20M+ 模型实际训练）

日期：2026-12-23（运行前写定）
目的：不再只做容量 smoke；在真实 v12 K=32 视频→音轨 4 对任务上，实际训练 **d=1600 的 `DynamicGeneralReadModel`（>20M 参数，含 fast/slow）**，检查 20M+ 模型能否跑通读/写/写回/state_dict；v12–v27 保留。
数据：v12 真实 preview 视频/音轨 K=32 pairs；每 episode 4 个不同视频码 key → 同一时刻 audio code；序列 `k1 v1 ... k4 v4 ? kq`；无 caption/教师/页表。
模型：`DynamicGeneralReadModel(d=1600)`；token+modality+GRU+注意力读+read/write 头；fast/slow；参数量 >20M（运行后报告准确数）。
训练：3 seeds 20262701/02/03；300 步；batch 1；Adam .002；clip 1.0；loss=CE(read)+CE(write)；fast 每步、slow 每 100 步 + 结束；CPU。
评测：固定 200 episode；随机基线 1/32；通过：read/write 均值 >=.80 且每 seed >=.70；无 NaN；写回 40 episode、state_dict 重载。
边界：真实视频/音轨 4 对 toy；20M+ 训练但任务仍小；不是完整 T2/T3/T4/T5/能力/整车；不发布。失败照报。
