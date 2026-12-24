# 预注册 · raw-field action-sweep v0（同一原始场景，动作必须参与）

日期：2026-12-24（运行前写定）
背景：raw-field v2 full .901 但 no_action .871，动作几乎无贡献——场景图像本身就能猜事件，不能算接触规则学习。本版修任务：同一原始观察，五种动作分别 step，事件由动作+场景共同决定；动作不再是冗余信息。
本版：RealRuleField 原始 RGB `[48,40,3]` + 动作 token 进同一个连续场（3-conv + 位置 + action token + attention）；训练 120 个场景模板 × 5 动作=600 条；测试 240 个模板 × 5 动作=1200 条（event 反馈来自世界）；3 seeds；50 epoch；无 k-means token、无规则符号、无手写规则。
判据：exploratory；报告 full/no_image/no_action；不设通过线；不是相元/L1；不发布。
