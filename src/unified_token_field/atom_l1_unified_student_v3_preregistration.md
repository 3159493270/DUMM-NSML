# 预注册 · L1 统一学生 v3（共享 CNN 7 头，600 epochs）

日期：2026-12-23（运行前写定）
背景：v2 300 epochs 3 seeds：digit .9630 / operators .9883 / grapheme .89 / initial .9003 / final .8683 / tone .8544 / graphic .8389；passed=false（graphic 和 tone 种子未达阈值）；v2 保留。
本版只加训练预算：同数据、同 7 头共享 CNN、同 3 seeds 20262871/72/73、同采样方式；**300→600 epochs**；判据不变（digit>=.90, operators>=.90, grapheme/initial/final/tone>=.85, graphic>=.90；每 seed；无 NaN）。
边界：独立 L1 学生、非统一场主干、非完整 L1；考卷不回流；不发布。失败照报。
