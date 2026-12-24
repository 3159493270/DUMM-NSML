# 预注册 · 真实素材神经 VQ-AE v0.2（软分配 + 更大 latent/隐藏层）

日期：2026-12-23（运行前写定）
背景：v0 塌缩 1–3/16 码；v0.1 dead-code reset 修到 16/16 码，但 MSE 仍差于 k-means（v0.1 均值：图像 .002730 / 音频 .209462 / 视频 .003705；k-means：.002117 / .116854 / .003056）。
本版改动：
- soft VQ：`probs=softmax(-d/tau)`（tau=.5），`q=probs@codebook`；straight-through `zq=z+(q-z).detach()`；
- 模型更大：hidden 64→128；latent 图像/视频 8→16、音频 16→32；K=16；
- steps 600→1200；lr 3e-4；仍每 50 步 dead-code reset；数据、seeds 20261401/02/03、无 caption/teacher 不变。
评测：每模态每 seed 的 holdout MSE、holdout 使用码数；与 v0.1 均值、k-means 基线比较。
通过判据（预注册）：每模态 3 seeds 平均 **码使用 >= 8**，且 **平均 holdout MSE <= v0.1 平均 MSE**；不承诺超过 k-means，超过/不超过都照实写。
边界：小样本真实素材 codebook 原型；不是完整 T3/T4/T5/能力/整车；不发布。失败照报。
