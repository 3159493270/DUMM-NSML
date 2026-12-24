# 预注册 · 统一场 v3.2 慢回放 + 长剪审计

日期：2026-12-23（运行前写定）
目的：在 v3.1 已训练的稳定动态读/写模型上，审计**慢循环回放**与**长剪（fast/slow 动态突触元素剪枝）**，看 read/write 是否掉、慢回放是否有恢复；v3 NaN 与 v3.1 结果保留。
对象：`field_dynamic_readwrite_v31_seed{20261271,72,73}.pt`（`StableDynamicModel`，370,944 参数；fast/slow 48×48）。
评测集：固定 200 个正常配对回忆 episode（rng 20261290），read_acc / write_acc；随机 .125。
流程（每 seed）：
1. 载入 v3.1 权重，报告 base read/write、fast/slow norm。
2. 对 fast 与 slow 的绝对值最小元素分别剪掉 10% / 30% / 50%（每个比例从 base 重新开始；独立、不是累计）。
3. 每个比例剪后，用固定 32 个 replay episode 做 100 步 slow replay（`slow_replay` 只改 slow；单位 h、矩阵范数<=1），再看 read/write 与 slow norm/ΔW。
4. base 参数（encoder/read/write heads）必须不变；fast 在 slow replay 前后不变；state_dict 重载 fast/slow 一致。
报告：每 seed × 每剪枝率的 read/write、pruned 元素数、slow_norm、Δslow max、slow 恢复；NaN 检查。
通过判据（预注册）：所有 seed、所有剪枝率，剪后 + slow replay 的 read_acc、write_acc 均 >= .80；无 NaN；base 参数不变。失败照报，不改判。
边界：只审计这个 toy 的 fast/slow 元素剪枝与慢 replay；不是结构长剪、完整 ΔW 审计、完整 T4、统一场架构、能力或整车；不发布。
