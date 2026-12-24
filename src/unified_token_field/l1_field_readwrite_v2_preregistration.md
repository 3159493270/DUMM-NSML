# 预注册 · L1 原子统一场 read/write v2（1200 steps，诊断 seed2 不收敛）

日期：2026-12-23（运行前写定）
背景：v1 600 steps 3 seeds 20263001/02/03：read/write 1.0/1.0、.245/.255、1.0/1.0；均值 .7483/.7517；passed=false；reload exact；seed2 未学出来；v1 保留。
本版只改训练预算：同数据（v10 冻结，9 个数字 key atom / 6 个图形 value atom，N=4）、同 `L1FieldReadModel` + fast/slow、同 3 seeds、同 batch 32、同 lr .002；**600→1200 steps**；判据不变（read/write 均值 >= .80 且每 seed >= .70；无 NaN；reload exact）。
边界：仍 toy L4-like field read/write；不是 L1 学习，不是统一场主干，不是论文证据；不发布。失败照报。
