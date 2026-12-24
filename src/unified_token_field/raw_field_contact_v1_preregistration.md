# 预注册 · raw-field contact v1（更多原始场景/更长训练；仍不是相元）

日期：2026-12-24（运行前写定）
背景：v0 仅 480 训练场景/30 epoch，raw RGB+action→10 事件 full 均值 .382（no_image .200、no_action .144）；是低分负结果。v1 只增加原始场景数和训练步数，检验“场里学反馈事件”是否能学到。
本版：同 v0 模型/输入（原始 RGB `[48,40,3]` + 动作 token；无 k-means token、无规则符号、无手写规则）；训练 `make_data(120)`=1200 场景、60 epoch；测试同 240 均衡 OOD；3 seeds；报告 full/no_image/no_action。
判据：exploratory；不设通过线；不是 L1/相元；不发布。
