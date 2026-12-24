# 预注册 · 相元 L1 部分：语言字形原图 → 声调相元

日期：2026-12-23（运行前写定）
目的：接字形/声母，补语言 L1 的声调片段：**字形原图 → CC-CEDICT 第一读音的声调**；不冒充全部语言相元。
数据：`field_v14_train.load_pairs()` 的 20 个字形；`build_phonology.parse_syllable` 取 tone（1..5）；用 3 个中文字体（msyh/simsun/simhei）渲染 32×32 灰度图、2 个字体（deng/simkai）留出；每字体每字 30 张（1800/1200）；无 caption/教师。
模型：独立小 CNN（Conv16→pool→Conv32→pool→FC128→5 声调类）；3 seeds 20262841/42/43；Adam .001；100 epochs；batch 64。
判据：留出字体 acc 均值 >= .85 且每 seed >= .80；无 NaN。
边界：只证明“字形图→声调相元”的片段；不含韵母/声母（已有）/语法/词义、不含重建；不是完整 L1/语言理解/统一场；不发布。失败照报。
