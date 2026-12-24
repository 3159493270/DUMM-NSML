# 预注册 · L1 原子统一场 read/write v3（扩大 key/value 池）

日期：2026-12-23（运行前写定）
背景：v2（1200 steps，key pool 9 数字 / value pool 6 图形）3 seeds read/write 全部 1.0/1.0；但池太小，不能说明 field read/write 能扩到更多 atom。
本版：同为 v10 冻结 operator①、同一 `L1FieldReadModel`、同 N=4、1200 steps、3 seeds 20263001/02/03；**把 key pool 加入 5 个算符 atom，value pool 加入 5 个算符 atom**；key/value 仍全部来自 v10 对 raw 数字/算符/图形 preset 的原子输出；判据不变（read/write 均值 >= .80 且每 seed >= .70；无 NaN；reload exact）。
边界：toy；不是 L1 学习，不是统一场主干，不是论文证据；池仍小；不发布。失败照报。
