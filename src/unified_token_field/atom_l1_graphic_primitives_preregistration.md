# 预注册 · 相元 L1 部分：图形 primitive 原图 → 图形 primitive 相元

日期：2026-12-23（运行前写定）
目的：补 L1 的图形片段：把 6 个图形 primitive 渲染图识别成对应相元；不冒充全部图形/全部相元。
词元：`multimodal_atoms.jsonl` 的 6 个 graphic primitive：point / line / curve / fill / layer / transform。
数据：程序生成 32×32 灰度原图，每类 200 张（共 1200）；随机位置、尺度、角度/层叠，无 caption/教师；固定 70% train / 30% holdout（840/360）。
模型：独立小 CNN（Conv16→pool→Conv32→pool→FC128→6）；3 seeds 20262861/62/63；Adam .001；100 epochs；batch 64。
判据：holdout acc 均值 >= .90 且每 seed >= .85；无 NaN。
边界：**合成 primitive 渲染图**，不是真实用户图形；只证明“6 个图形 primitive 图→相元”片段；不含其他图形/文字、不含原子→原图重建、不是完整 L1/图形理解/统一场；不发布。失败照报。
