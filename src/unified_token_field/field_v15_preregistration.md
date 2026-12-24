# 预注册 · 统一场 v15（真实视频→音轨 + 真实字形→声母 混合读/写）

日期：2026-12-23（运行前写定）
目的：在同一 flat 场里混合两种**真实来源**：v12 的真实视频帧码→同一时刻音轨码，以及 v14 的真实字形编码键→真实词典声母原子；每 episode 2 个视频键对 + 2 个字形键对；query 随机取一个；检验通用读（key mask=text|video）在混合模态上的 toy 记忆。
数据：v12 K=32 真实 preview 视频/音轨 pairs；v14 20 个字形种子→CEDICT 声母（14 个不同声母）；文本键用编码 key token（非原始 Unicode）；4 对同场；无 caption/教师/页表。
模型：`MixedDynamicReadModel`（`DynamicGeneralReadModel` 子类；key mask=(text|video)，pos<L-2；values 取下一位置；fast/slow；read/write 头；370,944 参数）。
训练：3 seeds 20262101/02/03；800 步；batch 32；Adam .002；clip 1.0；loss=CE(read)+CE(write)；fast 每步、slow 每 100 步 + 结束（归一化，范数<=1）。
评测：固定 200 episode；随机基线约 1/价值池；通过：read/write 均值 >=.80 且每 seed >=.70；无 NaN。
写回：40 episode；write_conf>=.90；同场追加 value token + `?` + 下一个 key；下一轮 read；state_dict 重载。
边界：真实视频/音轨 + 真实词典的 4 对 toy 记忆；不是完整 T2/T3/T4/T5、语言理解/统一场完整架构/能力/整车；不发布。失败照报。
