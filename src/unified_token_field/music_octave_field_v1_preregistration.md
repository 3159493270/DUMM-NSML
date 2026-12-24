# 预注册 · music octave rule field v1（更大数据/比较特征；仍不是相元）

日期：2026-12-24（运行前写定）
背景：v0 原始正弦八度等价测试 full 均值 .710（zero .510、shuffled .491）；只是高于 chance 的弱信号，seed 波动大。v1 只增加训练对 800→1600、epoch 60→80，并在共享编码后加 `|ea-eb|` 与 `ea*eb` 比较特征；输入仍是原始波形，不喂 token 词表；目标仍是八度比 vs 非八度比。
判据：exploratory；报告 full/zero_audio/shuffled_second_tone；不设通过线；不是 L1/相元；不发布。
