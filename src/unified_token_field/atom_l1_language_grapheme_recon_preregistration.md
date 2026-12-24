# 预注册 · 相元 L1 部分：字形相元 → 32×32 原图重建

日期：2026-12-23（运行前写定）
目的：补语言字形的 atom→raw：20 个字形相元 → 32×32 渲染图；只做字形，不冒充全部语言/完整 L1。
数据：`language_atoms.jsonl` 20 个 `lang.grapheme.*`；训练字体 msyh/simsun/simhei、留出字体 deng/simkai；每字体每字 30 张（train 1800 / holdout 1200）；32×32 灰度；无 caption。
模型：独立条件解码器 `Embedding(20,16) → Linear(16,128) → GELU → Linear(128,1024) → Sigmoid`；3 seeds 20262941/42/43；Adam .001；100 epochs；batch 64；MSE。
判据：holdout MSE 均值 <= .06 且每 seed <= .07；报告每类训练均值图基线；否则 fail。
边界：独立解码器、不是统一场主干；只覆盖 20 个字形的 atom→raw；不含声母/韵母/声调（已有识别）、语法/词义、数字/算符、图形/原生；不发布。失败照报。
