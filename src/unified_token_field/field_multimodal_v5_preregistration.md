# 预注册 · 统一场 v5（图像/图形/视频 key → 音频 value）

日期：2026-12-23（运行前写定）
目的：v4 只用图像 key→音频 value；本版把 **图像 / 图形 / 视频** 三种原生 key 混在同一场，value 统一为音频码本 token，继续检验统一场不是单模态/文字。
词元：
- key 三类，各 8 个 code：图像 `OFFSET["image"]+0..7`（k-means 图像码本）、图形 `OFFSET["graphic"]+0..7`（原生图形命令码）、视频 `OFFSET["video"]+0..7`（k-means 视频 patch 码）；key 总池 24；
- value：音频 `OFFSET["audio"]+0..15`（k-means 音频码本）；
- 查询标记 `?` 用 text byte；全部同一 flat 场；无 caption、无教师、无页表。
任务：每 episode 从 24 个 key 中取 4 个不同 key，各配 1 个音频 value（0..15 随机，可重复）；序列 `k1 v1 k2 v2 k3 v3 k4 v4 ? kq`；预测 kq 的音频 value；4 对同场。
模型：v2 的 `FieldReadWriteModel`（370,944 参数；读/写头）。
训练/评测：3 seeds 20261301/02/03；800 步；batch 32；Adam .002；clip 1.0；loss=CE(read)+CE(write)；固定 200 正常 episode；随机基线 1/16=.0625。
通过判据：3 seed read_acc 均值 >= .80 且每 seed >= .70；write_acc 同。
写回闭环：40 episode；write_conf >= .90 才追加；同场追加已写 audio token + `?` + 下一个 key 后下一轮 read；报告写入数/下一轮 acc。
边界：合成小样本码本/手工图形码；只是这个 4 对 toy；不是完整 T2/T3/T4/T5/统一场架构/能力/整车；不发布。失败照报，不改判。
