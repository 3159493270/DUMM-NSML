# 预注册 · 统一场 v22（数学原子加法：carry 真值喂 ones 头、推理用预测 carry）

日期：2026-12-23（运行前写定）
背景：v21 carry 头 holdout 均值 .9667，但 ones/joint .65；v21 保留。
本版只改两阶段监督：训练时 ones 头输入 `[z, true_carry_onehot]`（teacher-forced carry），推理时用 carry 头 argmax onehot；其余同 v20/v21：80 train/20 fixed random holdout、3 seeds 20262301/02/03、3000 步、batch 32、Adam .002、clip 1.0；随机基线 joint .05。
判据：推理（预测 carry）joint holdout 均值 >=.80 且每 seed >=.70；无 NaN。
边界：一位加法 toy；teacher-forced carry 不是完整数学/能力；不发布。失败照报。
