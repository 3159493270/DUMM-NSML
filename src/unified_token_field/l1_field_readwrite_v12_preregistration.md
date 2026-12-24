# 预注册 · L1 原子统一场 read/write v12（全原子池 235，非 40/42 小子集）

日期：2026-12-24（运行前写定）
背景：v6–v11 的 field read/write 只用 40 keys / 42 values（数学符号/算符/图形/语言子集）；用户要求相元原子表铺开，不能只在小子集上过。v12 测全原子池下的 read/write 是否仍成立。
本版：同 v11（v10 冻结、同 `L1FieldReadModel`、同 3 seeds、1200 steps、fast/slow 关闭、训练 N={2,4,6,8,10,12}）；把 `key_pool`/`val_pool` 从 40/42 子集改为 `load_atoms()` 加载的**全部 235 个原子 token**（`X_OFF+idx`，仍在 V=1792 内）；评测 N=2/4/6/8/10/12，另探索 N=14。
判据：N=4 read/write 均值≥.80 且每 seed≥.70；N=2/6/8/10/12 read/write 均值≥.60；无 NaN；reload exact。
边界：toy；全原子池里包含规则候选/多模态候选；不是 L1 学习、不是统一场主干、不是论文证据；不发布。失败照报。
