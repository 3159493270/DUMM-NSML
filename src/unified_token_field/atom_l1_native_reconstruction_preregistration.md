# 预注册 · 相元 L1 部分：原生 raw→code→raw 重建（冻结 k-means，已过/待补）

日期：2026-12-23（运行前写定）
目的：补 L1 的原生模态片段：用已有真实素材 k-means 码本做 raw→code→raw 重建，只报告 holdout MSE；不冒充学习型编码器。
数据/已有结果（只读审计，不重训）：
- 图像：6 张真实 CG，4 train / 2 holdout；K=16，4×4 patch；holdout MSE .002117。
- 视频：vol1 40 帧 train / vol2 20 帧 holdout；K=16，4×4 patch；holdout MSE .003056。
- 音频：真实音乐 track1 train / track2 holdout；K=16，10ms 帧；holdout MSE .116854。
判据（预注册阈值，仅限此审计）：image <= .010、video <= .010、audio <= .13；超过则对应模态 fail；全部 pass 才记 L1 native partial pass。
边界：**冻结 k-means**（不是端到端学习编码器）；音频用音乐 K16，不是 v12 preview 的 K32；preview K32 audio holdout MSE .241008 已知不过 .13；不含 raw→atom 语义、不含图形、不代表原生全学会；不发布。
