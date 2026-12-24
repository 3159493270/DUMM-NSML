# 预注册 · 统一场 v13（同场覆盖 / 一次纠正 + 重载后读）

日期：2026-12-23（运行前写定）
目的：补 T2 的覆盖/一次纠正：在 v12 的真实视频/音轨 8 对场上，**原地替换**某个 key 对应的 audio value token（不追加新页、不建页表），再查询；并保存完整 state_dict（模型+场状态）→新实例重载→再查；不重训模型。
对象：v12 权重 `field_v12_seed{20261901,20261902,20261903}.pt`；真实 preview 视频/音轨 K=32 pairs；无 caption/teacher/页表。
流程：每 seed 20 个 episode（N=8）；取一个 pair，把其 value 位置的 audio token 原地替换为另一个不同的 audio code；目标=新值；模型读 query key；报告 read_acc；保存 state_dict 后全新实例重载；报告重载一致和重载后 read_acc。
通过判据：3 seeds 共 60 个覆盖 episode，覆盖后 read_acc >= .95；重载 token/modality/field_len 完全一致；重载后 read_acc >= .95；无 NaN。
边界：toy 4 对/8 对真实视频/音轨记忆；一条 in-place token 覆盖，不是训练写门/完整 NSML/T2/T3/T4/T5/能力/整车；不发布。失败照报。
