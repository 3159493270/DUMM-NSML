# 预注册 · 统一场 v25（v15.1 混合模型的场状态进 state_dict + 跨会话读）

日期：2026-12-23（运行前写定）
目的：v10 只在 v9.1（视频/音轨）上验证过“模型+场 token 状态”跨会话；本版把最新的 v15.1 混合模型（视频→音轨 + 字形→声母）和它的场状态一起装进 state_dict，保存→全新实例重载→在重载后的同一场读下一轮；不重训、不改 v15.1。
对象：`field_v15_1_seed{20262201,20262202,20262203}.pt`；真实混合数据（32 视频码 + 20 字形/14 声母）。
流程：每 seed 20 个 first-turn episode；模型预测 + write_conf>=.90；写回 predicted value token 到同一场；追加 `?` + 下一个 key；保存完整 state_dict（含 state.token_ids/modality_ids/field_len）；全新 `MixedFieldCar` 重载；重载后读下一轮；目标=下一个 key 的 value。
判据：3 seeds 共 60 written episodes，下一轮 read >= .95；重载 token/modality/field_len 完全一致；无 NaN。
边界：toy 的 4 对真实混合记忆；不是完整 T2/T3/T4/T5/语言理解/统一场完整架构/能力；不发布。失败照报。
