# 预注册 · 统一场 v10（快照跨会话：模型 + 场 token 状态一起进 state_dict）

日期：2026-12-23（运行前写定）
目的：v8/v9 的 state_dict 目前只含模型/fast/slow；本版把**场 token 状态**（token_ids / modality_ids / field_len）与模型一起放进 state_dict，并做**新实例重载后下一轮读**，验证跨会话状态不丢；不重训模型、不改 v9.1 结果。
对象：v9.1 的 3 个训练权重 `field_real_av_v91_seed{20261711,20261712,20261713}.pt`；真实 preview 视频/音轨对（同 v9.1）；无 caption/teacher/页表。
流程：每 seed 取 20 个新 episode；构建 episode 场 → 模型预测 + write_conf >= .90 → 写回 audio token 到同一场 → 追加 `?` + 下一个 video key → 保存完整 state_dict（含 state.*）→ **全新 `UnifiedFieldCar` 加载 state_dict** → 比对 token 状态 → 在重载后的场里做下一轮 read；目标=下一个 key 的 audio code。
评测：写入数、重载状态一致、下一轮 read 正确率；3 seeds 汇总。
通过判据：3 seeds 共 60 个写入 episode 中下一轮 read 正确率 >= .95；每次 state_dict 重载 token/modality/field_len 完全一致；无 NaN。
边界：toy 4 对真实视频/音轨记忆；不训练、不是完整 T2/T3/T4/T5/统一场架构/能力/整车；不发布。
