# 预注册 · 统一场 v17（数学原子加法 mod 10：位置+因果注意力主干）

日期：2026-12-23（运行前写定）
背景：v16/v16.1/v16.2 用 1 层 GRU，train 全 1.0、holdout 全 0；随机 holdout 仍 0；结果保留。
本版只换**算子②主干**：`FieldAttentionModel`（token+modality+position embedding → 2 层 causal TransformerEncoder，d=128，4 heads，FFN 256，norm_first）替代 GRU；输入/输出/数据/划分/训练步数不变：数学原子数字 0..9、+、=；`a + b =` 预测 `(a+b) mod 10`；80 train/20 fixed random holdout（seed 20262400）；3 seeds 20262301/02/03；3000 步；batch 32；Adam .002；clip 1.0；随机基线 .1。
判据：holdout acc 均值 >=.80 且每 seed >=.70；无 NaN。
边界：一位加法 mod10 toy；不是完整数学/能力；不发布。失败照报。
