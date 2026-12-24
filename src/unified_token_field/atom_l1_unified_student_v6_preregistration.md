# 预注册 · L1 统一学生 v6（图形额外 3 次更新，600 epochs）

日期：2026-12-23（运行前写定）
背景：v5 600 epochs + graphic/initial 各额外一次：digit .979 / operators .9892 / grapheme .9047 / initial .9133 / final .885 / tone .8645 / graphic .875；passed=false，只剩 graphic 均值 .875、种子2/3 .8667/.8556 未达 .90；v5 保留。
本版只改训练任务采样：每 epoch 保留 4 个基础任务更新，再**额外更新 3 次 graphic 头**（不再额外 initial；base 语言 loss 仍含 4 头）；共 7 次更新/epoch；同数据、同共享 CNN、同 3 seeds 20262871/72/73、同 600 epochs、同学习率；判据不变（digit>=.90, operators>=.90, grapheme/initial/final/tone>=.85, graphic>=.90；每 seed；无 NaN）。
边界：独立 L1 学生、非统一场主干、非完整 L1；考卷不回流；不发布。失败照报。
