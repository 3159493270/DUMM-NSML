# 预注册 · image shape/color-invariance rule field v0（原始像素；不是相元）

日期：2026-12-24（运行前写定）
背景：规则场按必学课程建，图片域目前只有 primitive/码本；本版做第一条原生视觉规则测试：**形状同一性 + 颜色不变**。不喂 token 词表/文字 caption，输入是渲染的原始 32×32 RGB 图。
本版：3 类形状（circle/square/triangle），随机位置；一对图，标签 1 当两张是同一形状（颜色可不同），0 当不同形状。颜色按 split：训练 red/green/blue，测试 held-out yellow/cyan/magenta；位置随机。共享 Conv 图像场编码每图，再比较一对；训练 1200 对，测试 400 对；3 seeds；40 epoch。控制：zero_image、shuffled_second_image。
判据：exploratory；报告 full/zero/shuffled；不设通过线；不是 L1/相元，不是完整图片规则场；不发布。
