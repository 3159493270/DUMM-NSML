# 预注册 · v5 最小端到端：v10 学生（可训练）+ 全统一场 read/write（N=4）

日期：2026-12-23（运行前写定）
目的：把“冻结 v10 + 冻结 field”的 toy 往前推一步：**学生不再冻结**，raw 数字（key）/图形（value）经 v10 软输出 → atom embedding → 一个 field 序列 → read/write → 反向更新学生与 field；测最小端到端关联记忆。不是 L1 学习，不是论文证据。
数据：sklearn digits 数字样本（key，v10 digit head）；6 类合成图形（value，v10 graphic head）；N=4 组 key/value + query；目标=value atom token；全 xiāngyuán 同一场；无 caption。
模型：`JointL1FieldModel`：`L1UnifiedStudent`（可训练）+ 按 atom ID 的 token embedding + GRU + attention（key 偶数位置/value 下一位置/query 最后）+ read/write 头；soft token = softmax(logits) @ atom embedding。
训练：3 seeds 20263101/02/03；300 steps；batch 32；N=4；Adam .001；loss=read CE + write CE + .1*value-head CE；eval 200 episodes。
判据：read/write 均值 >= .80 且每 seed >= .70；loss finite；reload exact（样本写回可选）。
边界：仍是最小 toy：只数字/6 图形、N=4、池小；不是 L1 全过、不是统一场主干、不是论文证据；不发布。失败照报。
