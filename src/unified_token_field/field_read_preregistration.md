# 预注册 · 统一场配对回忆 v1（读算子 attention）

日期：2026-12-23（运行前写定）
目的：保留 v0 负结果（`field_recall_results.json`，normal 均值 .3883，passed=false），在**同一个 flat 统一 token 场**上测试一个显式的**读算子**能否完成配对回忆。
模型：`FieldReadModel`：共享 token embedding + modality embedding + 1 层 GRU 编码（`FieldModel.encode`，d=48），再加 **key-value attention 读头**：
- query：最后 query key 的隐状态 `q = Wq·h_last`
- keys：4 个 key 位置的隐状态 `k_i = Wk·h_{2i}`；values：对应 value 位置 `v_i = Wv·h_{2i+1}`
- 读：`attn = softmax(q·k_i/√d)`，`r = Σ attn_i v_i`，输出 `head(r)` 预测 value token。
- 同一个 flat 场，无页表、无 8-token 页、无分模态库、无 caption、无教师。

任务（与 v0 相同）：4 对数学原子 key/value；序列 `k1 v1 k2 v2 k3 v3 k4 v4 ? kq`；预测 `kq` 的 value；8 key（0..7）× 8 value（10..17）；3 seeds（20261241/42/43）；每 seed 800 步；batch 32；Adam lr=0.002；梯度裁剪 1.0；每步重采 episode；固定 200 正常 + 200 wrong-cue（换 query key，目标改为新 key value）。
通过判据（预注册）：3 seed 正常准确率均值 **>= 0.80**，且每 seed **>= 0.70**；随机基线 .125；wrong-cue 另行报告。
边界：只证明 read-operator 在这个 toy 任务上是否有效；不是完整 T2/T3/T4/T5、不是统一场完整架构、不是能力/整车；不发布。失败照报，不改判。
