# 预注册 · 统一场 v4（视觉 token → 音频 token 跨模态读/写）

日期：2026-12-23（运行前写定）
目的：把**原生图像码本 token** 和**原生音频码本 token**放进同一个 flat 场，做跨模态配对回忆（图像 patch key → 音频帧 value），验证不是只在数学原子/文字里能用；不引入文字 caption。
词元：图像码本 token（`OFFSET["image"] + code`，code 0..15；来自 `native_vq_codebooks.npz` 的 k-means 图像码本）作 key；音频码本 token（`OFFSET["audio"] + code`，code 0..15；音频 k-means 码本）作 value；查询标记 `?` 用 text byte；全部在一个 flat 场。
任务：每个 episode 随机取 4 个不同图像 key，各配 1 个音频 value（0..15 随机，可重复）；序列 `k1 v1 k2 v2 k3 v3 k4 v4 ? kq`；预测 kq 的音频 value。4 对同场，无页表、无分模态库、无 caption、无教师。
模型：v2 的 `FieldReadWriteModel`（共享 embedding + 1 层 GRU d=48 + key-value attention 读头 + 读/写头；370,944 参数）。
训练/评测：3 seeds 20261291/92/93；每 seed 800 步；batch 32；Adam .002；clip 1.0；loss=CE(read)+CE(write)；固定 200 个正常 episode；随机基线 16 个 value 等概率 → **0.0625**。
通过判据：3 seed read_acc 均值 >= .80 且每 seed >= .70；write_acc 同。
写回闭环：同 v2（40 episode；write_conf >= .90 才追加；同场追加已写 audio token + `?` + 下一个 image key，再下一轮 read；报告写入数/下一轮 acc）。
边界：合成小样本、k-means 码本（非 neural VQ）；只证明这个跨模态 toy 能用同一个场读/写；不是完整 T2/T3/T4/T5、统一场完整架构、能力或整车；不发布。失败照报，不改判。
