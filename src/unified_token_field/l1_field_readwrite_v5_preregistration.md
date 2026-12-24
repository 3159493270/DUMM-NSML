# 预注册 · L1 原子统一场 read/write v5（N=2/4/6 泛化评测）

日期：2026-12-23（运行前写定）
背景：v4 在固定 N=4 下 3 seeds read/write 1.0；只说明 N=4 的 toy 检索，没测模型对 episode 长度 N 的泛化；v4 保留。
本版：同 v10 冻结 operator①、同一 `L1FieldReadModel`、同 40/42 池、同 3 seeds、1200 steps、同训练（N=4）；**只增加 N=2/4/6 的评测**（模型结构不变，key 位置仍为偶数，query 为最后）；判据：N=4 read/write 均值 >= .80 且每 seed >= .70；N=2/6 read/write 均值 >= .60；无 NaN；reload exact。
边界：toy；不是 L1 学习，不是统一场主干，不是论文证据；池仍有限；不发布。失败照报。
