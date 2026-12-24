# 预注册 · 相元 L1 部分：图形 primitive 相元 → 32×32 原图重建

日期：2026-12-23（运行前写定）
目的：补图形 primitive 的 atom→raw：6 类 primitive → 32×32 合成图；只做这 6 类，不冒充全部图形/完整 L1。
数据：与 `atom_l1_graphic_primitives.py` 同一合成协议（point/line/curve/fill/layer/transform；每类 200 张，共 1200；840 train / 360 holdout）；无 caption。
模型：独立条件解码器 `Embedding(6,16) → Linear(16,128) → GELU → Linear(128,1024) → Sigmoid`；3 seeds 20262951/52/53；Adam .001；100 epochs；batch 64；MSE。
判据：holdout MSE 均值 <= .04 且每 seed <= .05；报告每类训练均值图基线；否则 fail。
边界：独立解码器、不是统一场主干；只覆盖 6 类合成图形 primitive；不含真实图形、数字/算符、语言、原生；不发布。失败照报。
