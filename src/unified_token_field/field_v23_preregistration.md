# 预注册 · 统一场 v23（数学原子加法：共享操作数相加 → 同类候选双线性打分）

日期：2026-12-23（运行前写定）
背景：v18–v22 的 MLP/双头/carry 都没把 ones/joint 推过 .80；v22 保留。
本版只换输出打分：`FieldBilinearAddModel` 读取位置 0、2 的**共享 token+modality embedding（无位置项）**相加得到 e；对 10 个结果数字候选的**共享 embedding**做点积 logits_c = e·cand_c；无 MLP/GRU/注意力；其余同 v19.1：数学原子数字 0..9、+、=；80 train/20 fixed random holdout（seed 20262400）；3 seeds 20262301/02/03；3000 步；batch 32；Adam .002；clip 1.0；随机基线 .1。
判据：holdout acc 均值 >=.80 且每 seed >=.70；无 NaN。
边界：一位加法 mod10 toy 的共享双线性打分；不是完整数学/能力；不发布。失败照报。
