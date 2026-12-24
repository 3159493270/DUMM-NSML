# 预注册 · L1 统一学生 v5（图形 + 声母各多一次更新，600 epochs）

日期：2026-12-23（运行前写定）
背景：v4 600 epochs + 额外 graphic 更新，3 seeds：digit .9605 / operators .9817 / grapheme .903 / initial .8883 / final .8706 / tone .8808 / graphic .8787；passed=false（graphic 均值/种子、initial seed2 .8475 未达阈值）；v4 保留。
本版只改训练任务采样：每 epoch 保留 4 个基础任务更新，再**额外更新一次 graphic 头**和**一次 initial 头**（共 6 次更新/epoch）；同数据、同共享 CNN、同 3 seeds 20262871/72/73、同 600 epochs、同学习率；判据不变（digit>=.90, operators>=.90, grapheme/initial/final/tone>=.85, graphic>=.90；每 seed；无 NaN）。
边界：独立 L1 学生、非统一场主干、非完整 L1；考卷不回流；不发布。失败照报。
