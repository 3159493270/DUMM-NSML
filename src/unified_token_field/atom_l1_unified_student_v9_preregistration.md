# 预注册 · L1 统一学生 v9（在 v8 基础上加语言额外更新，600 epochs）

日期：2026-12-23（运行前写定）
背景：v8（图形 400/类，v7 调度）7 个片段阈值全过：digit .9716 / operators .99 / grapheme .9186 / initial .9131 / final .8859 / tone .8839 / graphic .9398；passed=true。但三 seeds 桥诊断仅 12/11/9（seed2 错 curve，seed3 错 grapheme/initial/fill），说明逐题/种子不稳；v8 保留。
本版只改训练任务采样：在 v8 的 4 基础 + 4 graphic + 1 tone 更新之外，**每 epoch 再加 1 次 language 四头更新**（共 10 次更新）；同数据（图形 400/类）、同 7 头共享 CNN、3 seeds 20262871/72/73、600 epochs、学习率；判据不变（digit>=.90, operators>=.90, grapheme/initial/final/tone>=.85, graphic>=.90；每 seed；无 NaN）。
边界：独立 L1 学生、非统一场主干、非完整 L1；图形仍是合成图；考卷不回流；不发布。失败照报。
