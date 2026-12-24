# 预注册 · L1 统一学生 v8（图形数据加倍：400/类，600 epochs）

日期：2026-12-23（运行前写定）
背景：v7 使用图形 200/类（train 840 / holdout 360）时，digit .9747 / operators .9892 / grapheme .9139 / initial .9131 / final .8836 / tone .883 / graphic .8815；passed=false（只剩 graphic <.90）；v7 保留。
本版只改图形数据量：图形合成 400/类（6 类共 2400；train 1680 / holdout 720），其余数据、共享 CNN 7 头、3 seeds 20262871/72/73、600 epochs、v7 的额外更新方案（4 基础+4 图形+1 声调）与学习率全部相同；判据不变（digit>=.90, operators>=.90, grapheme/initial/final/tone>=.85, graphic>=.90；每 seed；无 NaN）。
边界：独立 L1 学生、非统一场主干、非完整 L1；图形仍是合成图；考卷不回流；不发布。失败照报。
