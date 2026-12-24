# 预注册 · L1 统一学生 v2（共享 CNN 7 头，300 epochs）

日期：2026-12-23（运行前写定）
背景：v1 共享 CNN（276,360 参数）100 epochs、3 seeds：digit .9358 / operators .9817 / grapheme .8497 / initial .8369 / final .8172 / tone .785 / graphic .75；未过阈值；v1 保留。
本版只加训练预算：同一数据、同一 7 头共享 CNN、同一 3 seeds 20262871/72/73、同一 batch/任务采样方式；**100→300 epochs**；其余判据不变（digit>=.90, operators>=.90, grapheme/initial/final/tone>=.85, graphic>=.90；每 seed；无 NaN）。
边界：仍独立 L1 学生、非统一场主干、非完整 L1；考卷不回流；不发布。失败照报。
