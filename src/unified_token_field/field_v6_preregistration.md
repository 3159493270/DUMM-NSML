# 预注册 · 统一场 v6（完整循环 toy：多模态 key → 音频 value + 读/写头 + fast/slow + 写回 + state_dict）

日期：2026-12-23（运行前写定）
目的：把现有部件第一次放进**同一个训练回路**：统一 flat 场（图像/图形/视频 key、音频 value、text 查询标记）+ key-value attention 读 + 可微写头 + fast/slow 动态突触 + 同场写回 + state_dict；v0/v1/v2/v3/v3.1/v4/v5 与全部负结果保留。
任务：与 v5 相同：24 个 key（image/graphic/video 各 code 0..7）→ 16 个 audio value（code 0..15）；4 对同场；序列 `k1 v1 k2 v2 k3 v3 k4 v4 ? kq`；预测 kq 的音频 value；无 caption、无教师、无页表。
模型：`StableDynamicModel`（v2 编码器/读头/写头 + fast/slow 48×48；370,944 参数）；隐状态 `H = H + H@fast + H@slow`。
训练：3 seeds 20261311/12/13；800 步；batch 32；Adam .002；clip 1.0；loss=CE(read)+CE(write)；每步 fast 归一化 Hebbian 更新（decay .99, lr .005，矩阵范数<=1）；每 100 步 + 结束各一次 slow replay（单位 h，replay_lr .005）。
评测：固定 200 正常 episode；read_acc/write_acc/write_conf；随机基线 .0625；通过线：3 seed read/write 均值 >= .80 且每 seed >= .70；无 NaN；fast/slow 有限。
写回闭环：40 episode；write_conf >= .90 才追加；同场追加 audio token + `?` + 下一个 key，下一轮 read；报告 40 内写入数/下一轮 acc；state_dict 重载检查。
边界：toy only；合成码本/手工图形码；不是完整 T2/T3/T4/T5、统一场完整架构、真实数据、能力或整车；不发布。失败照报，不改判。
