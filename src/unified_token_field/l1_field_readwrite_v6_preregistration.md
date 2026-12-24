# 预注册 · L1 原子统一场 read/write v6（训练时 N 变长 2/4/6）

日期：2026-12-23（运行前写定）
背景：v5 只在 N=4 上训练，N=2/4 1.0，但 N=6 读/写均值 .55/.5517，低于 .60；v5 保留。
本版只改训练数据分布：同 v10 冻结、同一 `L1FieldReadModel`、同 40/42 池、同 3 seeds、1200 steps、同 lr；**每个训练 batch 的 N 从 {2,4,6} 随机取**（同一 batch 内等长，避免变长 pad；不是只 N=4）；评测 N=2/4/6 各 200 episodes；判据：N=4 read/write 均值 >= .80 且每 seed >= .70；N=2/6 read/write 均值 >= .60；无 NaN；reload exact。
边界：toy；不是 L1 学习、不是统一场主干、不是论文证据；不发布。失败照报。
