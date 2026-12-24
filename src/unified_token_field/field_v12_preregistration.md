# 预注册 · 统一场 v12（真实视频/音轨，K=32 码本，N=8 训练评 4/8/16/32）

日期：2026-12-23（运行前写定）
目的：v11 的 K=16 只有 16 个 key；本版把真实视频/音轨码本扩到 **K=32**，训练 N=8，评 N=4/8/16/32，检验更大原生码本和更多 key 的统一场记忆；v8–v11 结果保留。
数据：真实 preview `vol1-50s-preview.mp4`；1200 帧、5011 音频帧；视频 64×64 的 4×4 patch，取 `frame*37 % 256`；音频 11,025Hz、10ms 帧；视频码本/音频码本均为真实素材 k-means **K=32**（音频码本用前 80% 帧训练、后 20% 报重建）。
模型：`DynamicGeneralReadModel`（按模态 mask 通用读 + fast/slow；370,944 参数）。
任务：取 N 个不同视频码时间点，key=视频码，value=同一时刻音频码；序列 `k1 v1 ... kN vN ? kq`；预测 audio value；只训 N=8；no caption/teacher/page table。
训练：3 seeds 20261901/02/03；800 步；batch 16；Adam .002；clip 1.0；loss=CE(read)+CE(write)；fast 每步、slow 每 100 步 + 结束（归一化，范数<=1）。
评测：固定 200 each for N=4/8/16/32；随机基线 1/32=.03125；通过：N=8 read/write 均值 >=.80 且每 seed >=.70；N=4/16/32 均值各 >=.60；无 NaN。
写回：N=8，40 episode；write_conf >=.90；同场追加 audio + `?` + 下一个 video key；下一轮 read；state_dict 重载。
边界：真实视频/音轨的 toy 记忆；K=32 k-means；不是完整 T2/T3/T4/T5/统一场架构/能力/整车；不发布。失败照报。
