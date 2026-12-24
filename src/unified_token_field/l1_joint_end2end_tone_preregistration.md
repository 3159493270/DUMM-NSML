# 预注册 · joint 端到端课程：20 字形 key → 声调 value（可训练学生 + field，冻结 600/解冻 600）

日期：2026-12-23（运行前写定）
背景：joint curriculum 已过 数字/图形、算符/图形、字形/图形；语言侧只练过字形 key，声调还没作为 value 进入端到端。现在把 value 换成 5 个声调（v10 tone head=5），生声调标签来自 `load_pairs()` + `parse_syllable` 的真实 pinyin 解析。
本版：3 seeds 20263101/02/03；20 字形作 key（head=2），同一字形的声调作 value（head=5）；N=4；B=32；1200 steps；前 600 冻结 v10，后 600 解冻；同 loss/lr；判据 read/write 均值 >= .80 且每 seed >= .70；loss finite；reload exact。
边界：toy；只字形→声调；声母/韵母/语法/词义都未进；不是 L1 全过、不是统一场主干、不是论文证据；不发布。失败照报。
