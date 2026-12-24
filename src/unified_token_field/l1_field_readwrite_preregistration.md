# 预注册 · L1 原子 → 统一场 → 可训练 read/write 最小实验

日期：2026-12-23（运行前写定）
目的：兑现“最小 end-to-end field 实验”：v10 学生把 raw 数字/图形编码成 L1 atom token，写进一个 `UnifiedTokenField`；再训练一个 field read/write 模型做 N=4 组 associative memory（key=数字 atom，value=图形 atom，query=key，target=value）。不是 L1 学习，不是论文证据，只测“L1 tokens 进统一场后能否被 read/write”。
数据：v10 对 digit 样本（0–9）和 6 个图形 preset 的预测 atom；key/value 都来自 v10 的 L1 输出；所有 token 在同一 `xiangyuan` 模态；4 对 key/value + query=key；训练/评测各按同一池随机采样；无 caption。
模型：`L1FieldReadModel`：`FieldModel(d=48)` + attention（key 位置=偶数位置，value 在下一位置，query=最后位置）+ read/write 头 + normalized fast/slow 缓冲。
训练：3 seeds 20263001/02/03；600 steps；batch 32；Adam .002；fast/slow 同 v8；eval 200 个 N=4 episode；测试 writeback + state reload。
判据：read 均值 >= .80 且每 seed >= .70；write 均值 >= .80 且每 seed >= .70；无 NaN；state reload exact。
边界：**保守 toy**：v10 是独立冻结学生，不是统一场主干；key/value 来自 v10 输出；不是 L1 全过、不是论文读/写证据、不是能力/发布；不发布。失败照报。
