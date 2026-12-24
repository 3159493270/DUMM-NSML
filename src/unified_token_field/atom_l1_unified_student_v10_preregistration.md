# 预注册 · L1 统一学生 v10（v9 数据/调度，900 epochs）

日期：2026-12-23（运行前写定）
背景：v9（v8 图形 400/类 + 每 epoch 额外 language 四头更新）7 片段阈值全过：digit .9858 / operators .9908 / grapheme .9155 / initial .9197 / final .8989 / tone .8978 / graphic .9421；passed=true。但 seed1 家教卷 11/12（Q11 transform），三 seeds 桥 11/12/12；v9 保留。
本版只加训练预算：同数据、同 7 头共享 CNN、同 v9 调度（4 基础 + 4 graphic + 1 tone + 1 language = 10 次更新/epoch）、同 3 seeds 20262871/72/73；**600→900 epochs**；判据不变（digit>=.90, operators>=.90, grapheme/initial/final/tone>=.85, graphic>=.90；每 seed；无 NaN）。
边界：独立 L1 学生、非统一场主干、非完整 L1；考卷不回流；不发布。失败照报。
