# 预注册 · 统一场配对回忆 v3（v2 读/写头 + fast/slow 动态突触）

日期：2026-12-23（运行前写定）
目的：把 v2 的**读头+写头**（370,944 参数，`field_readwrite_results.json`）与统一场里的**fast/slow 动态突触**接起来训练；v0 负结果、v1 读头、v2 读+写+写回都保留。
模型：`DynamicFieldReadWriteModel`：v2 编码器/attention 读头/读头/写头，加 `fast` / `slow` 两个 48×48 动态突触矩阵（`state_dict` buffer）；隐状态 `H = H + H@fast + H@slow`；读/写头不变。
任务：与 v2 相同（4 对数学原子，8 key × 8 value，序列 `k1 v1 ... k4 v4 ? kq`；3 seeds 20261261/62/63；每 seed 800 步；batch 32；Adam lr .002；clip 1.0；每步 loss=CE(read)+CE(write)）。
动态更新：
- 每步后 fast 在线更新（decay=.99, lr=.005；Hebbian 外积）
- 每 100 步做一次 slow replay（replay_lr=.005）；训练结束再做一次
- fast/slow 都进 state_dict；训练后保存/重载校验
评测：固定 200 正常 episode；报告 read_acc、write_acc、write_conf_mean；随机基线 .125。
通过判据：3 seed 的 read_acc 均值 >= .90 且每 seed >= .80；write_acc 同。
写回闭环：同 v2，40 个 episode；write_conf >= .90 才追加；同场追加 `?`+下一个 key 后下一轮 read；报告写入数/下一轮 acc；同时报告 fast/slow 范数。
边界：只证明“v2 读/写头 + fast/slow 在这个 toy 上能一起训练并写回”；不是完整 T2/T3/T4/T5、统一场完整架构、动态神经元/长剪/ΔW 审计、能力或整车；不发布。失败照报，不改判。
