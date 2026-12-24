# 预注册 · joint 多任务 all-7：一个 v10 + 一个 field 覆盖 数字/算符/字形 key 与 图形/声调/声母/韵母 value

日期：2026-12-23（运行前写定）
背景：多任务 joint 语言已过（字形 key → 图形/声调/声母/韵母）；数字/算符/字形各自单任务也过；但还不是一个模型覆盖现有 7 个原子族。本版把 6 个 task 放进同一个 v10、同一个 field、同一 read/write 头：
- digit key (10, head 0) -> graphic value (6, head 6)
- op key (5, head 1) -> graphic value (6, head 6)
- grapheme key (20, head 2) -> graphic (6, head 6)/tone (5, head 5)/initial (14, head 3)/final (12, head 4)
每 batch 随机 task；N=4；3 seeds 20263101/02/03；1200 steps；前 600 冻结 v10，后 600 解冻；同 loss/lr；每 task 200 次 eval；判据：每个 task read/write 均值 >= .80 且每 seed >= .70；loss finite；reload exact。
边界：仍是 toy（每族只用部分类/一个数据源，N=4）；不是 L1 全过、不是统一场主干、不是论文证据；不发布。失败照报。
