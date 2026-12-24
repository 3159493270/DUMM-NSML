# 预注册 · 统一场 v11（真实视频/音轨记忆：4 对 → 8 对训练，评 4/8/16 对）

日期：2026-12-23（运行前写定）
目的：v9.1 只做 4 对；本版在**同一真实视频/音轨**数据上检验更多 pair 的容量：训练 N=8，评 N=4/8/16（16 为 16 个不同视频码全取）。v8/v9/v9.1/v10 结果保留。
数据：v9.1 的真实 preview 视频/音轨 pairs（16 个视频码、K=16 音频码本）；4/8/16 个不同视频码的时间点各配同一时刻音频码；序列 `k1 v1 ... kN vN ? kq`；query 末位；value=audio；无 caption/teacher/页表。
模型：`DynamicGeneralReadModel`（按模态 mask 通用读 + fast/slow；370,944 参数）。
训练：3 seeds 20261801/02/03；只训 **N=8**；800 步；batch 16；Adam .002；clip 1.0；loss=CE(read)+CE(write)；fast 每步更新、slow 每 100 步 + 结束（归一化，范数<=1）。
评测：固定 200 episode each for N=4/8/16；随机基线 1/16=.0625；
通过判据：N=8 read/write 均值 >=.80 且每 seed >=.70；N=4、N=16 均值各 >=.60；无 NaN。
写回：N=8，40 episode；write_conf >=.90；同场追加 audio + `?` + 下一个 video key；下一轮 read；state_dict 重载检查。
边界：真实视频/音轨的 toy 记忆；不是完整 T2/T3/T4/T5/统一场架构/能力/整车；不发布。失败照报。
