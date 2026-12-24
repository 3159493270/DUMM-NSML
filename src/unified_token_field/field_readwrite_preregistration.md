# 预注册 · 统一场配对回忆 v2（读头 + 写头训练 + 写回下一轮）

日期：2026-12-23（运行前写定）
目的：在 v1（读头 toy 通过，`field_read_results.json`）基础上，把**写头**接进同一个模型并训练，再做“写回同一场→下一轮再读”的闭环 smoke；v0 负结果与 v1 结果都保留。
模型：`FieldReadWriteModel`：共享 token embedding + modality embedding + 1 层 GRU（d=48）+ key-value attention 读头；`read_head(r)` 与 `write_head(r)` 两个线性头（都从同一读向量 r 出）；无页表、无 8-token 页、无 caption、无教师。

## 任务
与 v0/v1 相同：4 对数学原子 key/value；序列 `k1 v1 k2 v2 k3 v3 k4 v4 ? kq`；预测 kq 的 value；8 key（0..7）× 8 value（10..17）。
- 3 seeds：20261251 / 20261252 / 20261253
- 每 seed 800 步；batch 32；Adam lr=0.002；梯度裁剪 1.0；每步重采；每步 loss = CE(read_logits, target) + CE(write_logits, target)
- 评测：固定 200 个正常 episode；报告 read_acc、write_acc、write_confidence 均值；随机基线 .125。
- 通过判据：3 seed 的 read_acc 均值 >= .90 且每 seed >= .80；write_acc 同；
- 写回闭环：取固定 40 个正常 episode，用 write_head argmax + softmax 置信度 >= .90 才把该 token 追加到同一 flat 场；再在同一场追加 `?` + 另一个 key，做下一轮 read；报告写入成功数、下一轮 read_acc；不设额外通过线（如实报告）。
- 边界：只证明这个 toy 的读/写头训练与同场追加闭环；不是完整 T2/T3/T4/T5，不是完整统一场/能力/整车；不发布。失败照报，不改判。
