# 预注册 · joint 多任务：同一个 v10 + 同一个 field 学 字形→图形/声调/声母/韵母

日期：2026-12-23（运行前写定）
背景：目前每个 joint 课程只练一个 value head（图形/声调/声母/韵母各自一个模型），不是“一个场学多种相元”。本版把四个 task 放进同一学生、同一 field、同一 read/write 头：key 固定 20 字形（head=2），value task 随机取 graphic(6)/tone(5)/initial(14)/final(12)；同一 episode 的 N=4、query 最后。
本版：3 seeds 20263101/02/03；每 batch 随机 task（同 batch 同一 task）；1200 steps；前 600 冻结 v10，后 600 解冻；同 loss/lr；每 task 200 次 eval；判据：**每个 task** read/write 均值 >= .80 且每 seed >= .70；loss finite；reload exact。
边界：toy；只字形 key、四个 value task；数字/算符/数学定理/语法/词义/原生未进；不是 L1 全过、不是统一场主干、不是论文证据；不发布。失败照报。
