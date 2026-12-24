# 预注册 · 统一场 v3.1（归一化 fast/slow；v3 数值爆炸后的稳定版）

日期：2026-12-23（运行前写定）
背景：v3（`field_dynamic_readwrite_preregistration.md`）在 fast/slow Hebbian 更新下训练 3 seeds 全 NaN（`field_dynamic_readwrite_results.json`：read/write 0、fast/slow nan）；v3 负结果保留，不改判。
本版只改一处稳定性：fast/slow 的 Hebbian 输入改为**单位范数** `h/||h||`，并在更新后把矩阵范数夹到 <=1；其余模型、任务、seeds 编号规则、训练步数/学习率/判据不变；另报告 NaN 检查。
- 模型：`DynamicFieldReadWriteModel`（v2 读/写头 + fast/slow 48×48，370,944 参数）；`H=H+H@fast+H@slow`
- 任务：4 对数学原子配对回忆；3 seeds 20261271/72/73；800 步；batch 32；Adam .002；clip 1.0；loss=CE(read)+CE(write)
- 动态：每步 fast 更新（decay=.99, lr=.005，单位 h 外积，范数夹 <=1）；每 100 步 slow replay（replay_lr=.005，单位 h 外积）；结束再 replay 一次
- 评测：固定 200 正常 episode；报告 read_acc/write_acc/write_conf_mean；随机基线 .125
- 通过判据：3 seed read_acc 均值 >= .90 且每 seed >= .80；write_acc 同；且所有训练 loss/fast/slow 有限（无 NaN）
- 写回闭环：同 v2（40 episode，阈值 .90，同场追加 `?`+下一个 key 后下一轮 read）
- 边界：toy only；不是完整 T2/T3/T4/T5/统一场架构/能力/整车；不发布。失败照报。
