# 预注册 · joint 端到端课程：20 字形 key → 6 图形 value（可训练学生 + field，冻结 600/解冻 600）

日期：2026-12-23（运行前写定）
背景：joint curriculum 已过数字/图形 10/6 和算符/图形 5/6；现在把 key 换成 20 个字形（v10 grapheme head=2），value 仍 6 图形；开始把端到端软 token 课程扩到语言字形原子族。
本版：3 seeds 20263101/02/03；key head=2（20 类，token IDs 为 lang.grapheme），value head=6（6 图形）；N=4；B=32；1200 steps；前 600 冻结 v10，后 600 解冻；同 loss/lr；判据 read/write 均值 >= .80 且每 seed >= .70；loss finite；reload exact。
边界：toy；只字形→图形，不是语言声母/韵母/声调，不是 L1 全过、不是统一场主干、不是论文证据；不发布。失败照报。
