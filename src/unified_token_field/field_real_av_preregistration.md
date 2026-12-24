# 预注册 · 统一场 v9（真实视频帧→真实视频音轨：时间对齐的跨模态读/写）

日期：2026-12-23（运行前写定）
目的：不用合成/随机配对，改用真实项目视频 `vol1-50s-preview.mp4` 的**画面帧与同一时刻音轨**：key = 视频帧中心 patch 的视频码（真实画面），value = 同一时刻音频帧音频码（真实音轨）；检验统一场/通用读在真实时间对齐数据上的 toy 记忆。
数据：`G:/DSH RUN/ace-step/out/v15-two-volumes/preview/vol1-50s-preview.mp4`（1280×720, 24fps, AAC 48k）；视频帧 64×64、中心 4×4 patch；音频降采样 11,025 Hz、10ms 帧；码本用真实素材 k-means 码本（K=16）。
任务：从样本中取 4 个 **视频码互不相同** 的时间点作 4 对（key=video code, value=audio code）；序列 `k1 v1 ... k4 v4 ? kq`；预测 kq 对应 audio code；查询 `?` 用 text byte；全部同一 flat field；no caption/teacher/page table。
模型：`DynamicGeneralReadModel`（通用模态 mask 读 + fast/slow + read/write 头；370,944 参数）。
训练/评测：3 seeds 20261701/02/03；只训 N=4；800 步；batch 32；Adam .002；clip 1.0；loss=CE(read)+CE(write)；每步 fast 更新、每 100 步 + 结束 slow replay（归一化，范数<=1）；固定 200 episode；随机基线 1/16=.0625；通过：read/write 均值 >=.80 且每 seed >=.70；无 NaN。
写回：40 episode；write_conf >=.90 才追加；同场追加 audio token + `?` + 下一个 video key 后下一轮 read；state_dict 重载检查。
边界：真实视频/音轨的 4 对 toy 记忆；码本是外部真实素材 k-means；不是完整 T3/T4/T5、统一场完整架构、能力或整车；不发布。失败照报。
