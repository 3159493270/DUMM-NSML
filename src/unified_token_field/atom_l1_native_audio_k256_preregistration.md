# 预注册 · 相元 L1 部分：preview 音频 K=256 码本重建

日期：2026-12-23（运行前写定）
背景：v12 preview 音频 K=32 holdout MSE .241008，超过 L1 阈值 .13；L1 native 目前只在 image/video/audio_music K16 通过。
本版：从 preview 视频音轨（11,025 Hz、10ms、110 样本帧）训练 **K=256** k-means 码本（前 80% 帧训练、后 20% 留出）；只报告 holdout MSE；不训练神经编码器。
判据：holdout MSE <= .13 才记 L1 preview audio partial pass；否则保留负结果。
边界：**冻结 k-means**，不是学习型端到端编码器；K=256 码本只是重建；不代表 raw→atom 语义或音频理解；不发布。失败照报。
