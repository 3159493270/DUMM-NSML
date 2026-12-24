# 预注册 · 统一场 20M 级容量 smoke（不训练）

日期：2026-12-23（运行前写定）
目的：把统一场 `FieldModel` 从 370k 扩到 >20M 参数，验证同一 flat field、同一读/写/状态代码在大模型上至少能 forward/backward、梯度有限、state_dict 可存；**不训练、不宣称能力**。
模型：`FieldModel(vocab_size=1792, num_modalities=7, d=1600)`；期望参数 >20M；输入用 `field_v12_field.json` 的真实视频/音轨 8 对 + query 场 token；CPU；无 caption/页表。
判据：参数 >=20,000,000；forward loss 有限；backward 所有用到梯度有限；state_dict 参数总数与模型一致；无 NaN。**不设能力/准确率线**。
边界：只是容量/代码通道 smoke；不是 20M 训练完成、不是 500M、不是完整 T2/T3/T4/T5/能力/整车；不发布。失败/慢照报。
