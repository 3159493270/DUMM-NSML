# 预注册 · 真实视频→同一时刻音轨 v9.1（修 v9 的 4-key/音轨码本限制）

日期：2026-12-23（运行前写定）
背景：v9 真实视频中心 patch 只有 4 个不同视频码，且音频码本来自音乐素材，不是该视频音轨；v9 结果保留。
本版只改数据/码本：
- 音频码本：从 `vol1-50s-preview.mp4` 的**真实音轨**（11,025 Hz、10ms 帧）学 k-means 音频码本 K=16；
- 视频 key：每个时间点从该帧 256 个 4×4 patch 中按固定 `(frame*37 % 256)` 取一个 patch 编码，增加视频码多样性（不再只用中心 patch）；
- 其余任务/模型/指标同 v9：4 个不同视频码的时间点→同一时刻音频码；`DynamicGeneralReadModel`（370,944 参数，通用读+fast/slow）；3 seeds 20261711/12/13；800 步；只训 N=4；写回 40 episode。
通过判据：distinct video codes >= 8（不再只有 4）；3 seeds read/write 均值 >=.80 且每 seed >=.70；无 NaN；state_dict 重载一致。
边界：真实视频/音轨的 4 对 toy；音频码本 K=16；无 caption/teacher/页表；不是完整 T3/T4/T5、能力或整车；不发布。失败照报。
