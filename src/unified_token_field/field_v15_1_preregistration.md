# 预注册 · 统一场 v15.1（把“写回后第二轮”纳入训练，修 v15 的 36/40）

日期：2026-12-23（运行前写定）
背景：v15 read/write 1.0，但写回后下一轮 36/40=.9；失败都属于训练时没见过“写回 token + 第二次查询”的序列。v15 结果保留。
任务：同一真实混合数据（2 视频→音轨 + 2 字形→声母，4 对）；除了 first-turn，还构造 second-turn 序列：
`pairs + ? + qkey1 + writeback_value1(true) + ? + qkey2`；目标=第二个 key 的 value。
模型：`MixedWritebackReadModel`（v15 混合读头 + key mask=text|video 且 **pos < first '?' marker**，避免第一轮 query marker/query key 被当 key；fast/slow；read/write 头）。
训练：3 seeds 20262201/02/03；800 步；batch 32；step 交替 first-turn / second-turn；Adam .002；clip 1.0；loss=CE(read)+CE(write)；fast 每步、slow 每 100 步 + 结束（归一化，范数<=1）。
评测：固定 200 first-turn + 200 second-turn（second 用 true writeback value）；随机基线按价值池；通过：first 与 second 的 read/write 均值 >=.80 且每 seed >=.70；无 NaN。
写回：40 episode；write_conf>=.90；同场追加 predicted value + `?` + 下一个 key；下一轮 read；state_dict 重载。
边界：4 对真实混合 toy 记忆；不是完整 T2/T3/T4/T5/语言理解/统一场完整架构/能力/整车；不发布。失败照报。
