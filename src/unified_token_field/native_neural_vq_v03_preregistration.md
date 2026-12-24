# 预注册 · 真实素材神经 VQ-AE v0.3（hard VQ + 大模型 + 早停 dead reset）

日期：2026-12-23（运行前写定）
背景：v0.1 hard VQ 修到 16/16 码但 MSE 不如 k-means；v0.2 soft VQ 码用满但 holdout MSE 大幅变差（图像均值 .477 / 音频 1.009 / 视频 .445）。怀疑 v0.2 的晚段 dead reset 把 decoder 未适配的新码留给 holdout。
本版：
- 回到 v0.1 的 hard VQ（straight-through，不用 soft q；tau 移除）；
- hidden 128、latent 图像/视频 16、音频 32、1200 步、lr 3e-4、K=16；
- dead-code reset 仅在前 600 步执行（step < 600）；后 600 步不再重置，让 encoder/decoder/codebook 稳定；
- seeds 20261401/02/03、数据、评估集、无 caption/teacher 不变。
评测：每模态每 seed holdout MSE、码使用数、reset 次数；与 v0.1 均值、k-means 基线比较。
通过判据：三模态平均码使用 >=8，且平均 holdout MSE <= v0.1 均值（.002730/.209462/.003705）；不承诺超过 k-means，结果照实写。
边界：小样本真实素材 codebook 原型；不是完整 T3/T4/T5/能力/整车；不发布。失败照报。
