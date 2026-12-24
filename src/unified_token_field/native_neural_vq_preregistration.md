# 预注册 · 真实素材神经 VQ 码本 v0（图像/音频/视频）

日期：2026-12-23（运行前写定）
目的：把当前 k-means 码本升级为**神经 VQ 自编码器**（encoder + codebook + decoder，straight-through），来源仍是真实项目 CG/音乐/动画帧；不引入文字 caption，不引入教师；只比 codebook 重建误差和统一场装配，不宣称能力。
数据：
- 图像：CG 6 张（4 train / 2 holdout），128×128 灰度、4×4 patch（4096/2048）
- 音频：2 首真实音乐 wav（track1 train / track2 holdout），约 11k mono、10ms 帧（1017/982）
- 视频：vol1 preview 40 帧 train / vol2 animatic 20 帧 holdout，64×64、4×4 patch（10240/5120）
模型（每模态独立小 VQ-AE；codebook K=16）：
- 图像/视频：16 → 64 → latent 8 → K=16 codebook → 64 → 16
- 音频：110 → 64 → latent 16 → K=16 codebook → 64 → 110
训练：3 seeds 20261401/02/03；每模态每 seed 600 步；batch 256（图像/视频）/128（音频）；Adam 1e-3；loss = 重建 MSE + 0.25×commitment（z 到 codebook 的 MSE；straight-through）；无 teacher、无 caption。
评测：固定 holdout 的 patch/frame 重建 MSE；与 k-means 基线（image .002117 / audio .116854 / video .003056）比较；记录 codebook 使用数、NaN 检查。**不设人为通过线**，结果照报。
统一场装配：用训练好的 neural VQ 码本编码 holdout 图像 48×48、holdout 视频 2 帧 64×64、holdout 音频 0.2s，加 text/math/graphic/118 相元原子，进一个 flat 场；报告 token 数、single_field、page_table、重载一致；FieldModel（随机初始化）forward/backward smoke。
边界：小样本真实素材 + 小 VQ-AE；只验证 codebook/场装配；不是完整 T3/T4/T5、能力或整车；不发布。失败照报。
