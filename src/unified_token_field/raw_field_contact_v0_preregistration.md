# 预注册 · raw-field contact v0（原始感知+动作+世界反馈；无 token 词表）

日期：2026-12-24（运行前写定）
背景：用户纠偏——训练静态权重不是喂词表/token 映射；相元应放到场里，由感知+接触+反馈学。前一轮 `crossmodal_field_add_v0` 只是 token readout，已降级，不作为相元学习。
本版：用 RealRuleField 原始 RGB 观测（48×40×3）、动作（5 类）和世界事件反馈；一个共享连续场（Conv patch encoder → 连续 patch tokens + action token → attention → event head）；**不使用** k-means 图像 token、候选规则符号 token、手写规则表或人工标签；训练目标只来自世界事件反馈；3 seeds；训练 480 场景，测试 240 均衡 3–5 块 OOD（`scene_bal`）。
判据：只做 exploratory 报告，不设“通过”线；报告 full event acc、no_image（零图）、no_action（零动作）控制；失败照报。
边界：toy；不是 L1/相元/完整 v5；无慢循环、无权重固化；不发布。
