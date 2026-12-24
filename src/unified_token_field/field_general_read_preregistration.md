# 预注册 · 统一场 v7（通用读算子：可变 pair 数，不写死 0:8:2 位置）

日期：2026-12-23（运行前写定）
背景：v1–v6 的读头写死了 key/value 位置 `0:8:2 / 1:8:2`；本版改成**按模态 key mask** 的通用读：key 位置由 `modality in {image, graphic, video}` 决定，value 取相邻下一个位置（audio），query 取最后位置；不写死 pair 数量。
任务：与 v5 同类：24 key（image/graphic/video 各 0..7）→16 audio value（0..15）；变量 N 对；序列 `k1 v1 ... kN vN ? kq`；预测 kq 的 audio value；无 caption/教师/页表。
模型：`GeneralReadModel`：v2 编码器（共享 embedding + 1 层 GRU d=48）+ q/k/v 投影 + masked attention 读头 + read/write 头；读时 `scores` 只对 key 位置（模态为 image/graphic/video，且位置在 query 之前）softmax，value 取 `H[i+1]`。
训练：3 seeds 20261321/22/23；**只训练 N=4**；800 步；batch 32；Adam .002；clip 1.0；loss=CE(read)+CE(write)；读/写头同 v2。
评测：固定 200 episode each for **N=2 / N=4 / N=6**（N=2、6 未训练）；随机基线 .0625；通过判据：N=4 read/write 均值 >= .80 且每 seed >= .70；N=2 与 N=6 均值各 >= .60（泛化）；同时报告 writeback：N=4，40 episode，阈值 .90，同场追加 audio token + `?` + 下一个 key 后下一轮 read。
边界：合成码本/手工图形码；只是这个配对回忆 toy 的通用读；不是完整 T2/T3/T4/T5/统一场架构/能力/整车；不发布。失败照报，不改判。
