# 预注册 · L1 统一学生 v4（图形头多一次更新，600 epochs）

日期：2026-12-23（运行前写定）
背景：v3 600 epochs 3 seeds：digit .9741 / operators .9867 / grapheme .8997 / initial .9108 / final .8808 / tone .8658 / graphic .8694；passed=false（graphic 均值 .8694、seed2/3 .8444/.8722 未达 .90）；v3 保留。
本版只改训练任务采样：每 epoch 在 4 个任务更新之外，**再额外更新一次 graphic 头/共享主干**（不复制数据、不改模型/数据/种子/学习率）；600 epochs；其余同 v3；判据不变（digit>=.90, operators>=.90, grapheme/initial/final/tone>=.85, graphic>=.90；每 seed；无 NaN）。
边界：独立 L1 学生、非统一场主干、非完整 L1；考卷不回流；不发布。失败照报。
