# 预注册 · 真实素材神经 VQ-AE v0.1（修码本塌缩）

日期：2026-12-23（运行前写定）
背景：v0 三模态 3 seeds 全部塌缩到 1–3/16 个码，holdout MSE 差于 k-means；v0 负结果保留。
本版只改训练稳定机制：
- 每 50 步做 dead-code reset：当前 batch 未被使用的 code 用随机 encoder 输出（加 0.01 噪声）重置；记录 reset 次数；
- 学习率 1e-3 → 3e-4；commitment 0.25 保持不变；K=16、600 步、seed 20261401/02/03 不变；
- 数据、模型结构、评估集不变；仍无 caption/teacher。
评测：每模态每 seed 的 holdout MSE、holdout 使用码数（0..16）、reset 次数；与 v0 和 k-means 基线比较。
通过判据：每模态 3 seeds 平均 **holdout 使用码数 >= 8**（不再 1–3 个码）；holdout MSE 照报；**不承诺超过 k-means**，超过/不超过都如实写。
边界：小样本真实素材 codebook 原型；不是完整 T3/T4/T5/能力/整车；不发布。失败照报。
