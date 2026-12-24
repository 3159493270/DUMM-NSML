# 预注册 · L1 原子统一场 read/write v4（扩到语言/字形的更大 pool）

日期：2026-12-23（运行前写定）
背景：v3 把 key/value pool 扩到 14/11（数字+算符 / 图形+算符）后，3 seeds read/write 仍全 1.0；但还不是语言与字形的 atom，池仍小。
本版：同为 v10 冻结 operator①、同一 `L1FieldReadModel`（FieldModel+attention+fast/slow）、N=4、1200 steps、3 seeds 20263001/02/03；**key pool 加入 v10 的 20 个字形预测 atom；value pool 加入 v10 的字形/声母/韵母/声调预测 atom**；仍全部来自 v10 对 raw 数字/算符/图形/字形及输入中文字形的 heads 输出；判据不变（read/write 均值 >= .80 且每 seed >= .70；无 NaN；reload exact）。
边界：toy；不是 L1 学习、不是统一场主干、不是论文证据；池仍有限，v1/v2/v3 保留；不发布。失败照报。
