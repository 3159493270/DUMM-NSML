# 预注册 · L1 原子统一场 read/write v10（可训全秩 slow ΔW）

日期：2026-12-24（运行前写定）
背景：v9 关闭 fast/slow 后 N=8 .957、N=10 .832，反而高于 v8 的 .860/.728；说明当前 Hebbian fast/slow 无收益甚至略损。下一步测“可训 slow ΔW”是否能让慢状态有贡献。
本版：同 v9（同 v10 冻结、同 `L1FieldReadModel`、同 40/42 池、同 3 seeds、1200 steps、训练 N 从 {2,4,6,8,10} 随机取、fast/slow 保持 0）；在 `hidden` 里加一个可训全秩 `mem_delta`（48×48，零初始化），即 `H + H@fast + H@slow + H@mem_delta`；`mem_delta` 进 state_dict。
判据：同 v8/v9（N=4 均值≥.80 且每 seed≥.70；N=2/6/8/10 read/write 均值≥.60；无 NaN；reload exact）；另探索性 N=12。
边界：toy；不是 L1 学习、不是统一场主干、不是论文证据；不发布。失败照报。
