# 预注册 · 统一场 v20（数学原子加法：显式 ones + carry 双头）

日期：2026-12-23（运行前写定）
背景：v19 的 holdout .65；查错发现 9 个 sum<10 的 holdout 全对，11 个 carry 只对 4 个——大量错误集中在进位。v19/v19.1 结果保留。
本版只改输出头：`FieldOperandSumCarryMLP` 读取操作数 embedding 相加后的特征，共享 hidden 256，训练两个头：ones=(a+b)%10（10 类）、carry=(a+b)>=10（2 类）；联合正确=ones 与 carry 都对；数据/80 train/20 random holdout/3 seeds 20262301/02/03/3000 步/Adam .002/clip 1.0 与 v19 相同；随机基线 .1*.5=.05。
判据：联合 holdout 均值 >=.80 且每 seed >=.70；无 NaN。
边界：一位加法 toy 的进位显式监督；不是完整数学/多位数/能力；不发布。失败照报。
