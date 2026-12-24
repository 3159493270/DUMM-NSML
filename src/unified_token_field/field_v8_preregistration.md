# 预注册 · 统一场 v8（通用读 + fast/slow + 写回 + state_dict）

日期：2026-12-23（运行前写定）
目的：把 v7 的**通用读**（按模态 mask，不写死 0:8:2）与 v6 的 **fast/slow 动态突触 + 同场写回 + state_dict** 合到一个模型；v0–v7/所有负结果保留。
任务：v5/v7 同款：图像/图形/视频 24 key → 音频 16 value；N=2/4/6 pairs；序列 `k1 v1 ... kN vN ? kq`；预测 kq 的 audio value；**只训练 N=4**；no caption/teacher/page table。
模型：`DynamicGeneralReadModel` = `GeneralReadModel`（共享 embedding + 1 层 GRU d=48 + q/k/v 投影 + masked attention 读头 + read/write 头）+ fast/slow 48×48 buffer；`H=H+H@fast+H@slow`；370,944 参数。
训练：3 seeds 20261601/02/03；800 步；batch 32；Adam .002；clip 1.0；loss=CE(read)+CE(write)；每步 fast 归一化 Hebbian 更新（decay .99, lr .005，矩阵范数<=1）；每 100 步 + 结束各一次 slow replay（单位 h，replay_lr .005）。
评测：固定 200 each for N=2/4/6；随机 .0625；通过：N=4 read/write 均值 >=.80 且每 seed >=.70；N=2、N=6 均值 >=.60；无 NaN。
写回：N=4，40 episode；write_conf >=.90 才追加；同场追加 audio token + `?` + 下一个 key 后下一轮 read；state_dict 重载检查。
边界：toy only；合成码本/手工图形码；不是完整 T2/T3/T4/T5/统一场完整架构/能力/整车；不发布。失败照报。
