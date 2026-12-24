# 预注册 · 相元 L1 部分：算符相元 → 32×32 原图重建

日期：2026-12-23（运行前写定）
目的：接数字 atom→raw，补算符相元的 atom→raw：算符相元 `+ - * / =` → 32×32 渲染图；只做 5 个算符，不冒充全部相元/完整 L1。
数据：与 `atom_l1_math_operators_v2.py` 同一渲染协议：训练字体 Arial/Times/Calibri、留出字体 Consolas/Segoe UI，每字体每算符 40 张（train 600 / holdout 400），32×32 灰度；无 caption。
模型：独立条件解码器 `Embedding(5,16) → Linear(16,128) → GELU → Linear(128,1024) → Sigmoid`；目标 0..1；3 seeds 20262931/32/33；Adam .001；100 epochs；batch 64；MSE。
判据：holdout MSE 均值 <= .02 且每 seed <= .025；报告每类训练均值图基线；否则 fail。
边界：独立解码器、不是统一场主干；只覆盖 5 个算符的 atom→raw；不含数字（已有）、定理/法则、语言、图形、完整 raw↔atom；不发布。失败照报。
