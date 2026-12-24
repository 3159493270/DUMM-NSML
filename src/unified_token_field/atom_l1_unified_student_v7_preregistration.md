# 预注册 · L1 统一学生 v7（图形额外 4 次 + 声调额外 1 次，600 epochs）

日期：2026-12-23（运行前写定）
背景：v6 600 epochs + 额外 3 次 graphic 更新：digit .9698 / operators .9892 / grapheme .9114 / initial .9086 / final .8872 / tone .8653 / graphic .8824；passed=false（graphic 仍 .8824，tone seed3 .8458）；v6 保留；家教卷诊断 11/12，Q8 曲线→point。
本版只改训练任务采样：每 epoch 保留 4 个基础任务更新，再**额外 4 次 graphic 更新**（base +4 = 5 次图形）和**额外 1 次 tone 更新**（共 9 次更新/epoch）；同数据、共享 CNN、3 seeds 20262871/72/73、600 epochs、学习率；判据不变（digit>=.90, operators>=.90, grapheme/initial/final/tone>=.85, graphic>=.90；每 seed；无 NaN）。
边界：独立 L1 学生、非统一场主干、非完整 L1；考卷不回流；不发布。失败照报。
