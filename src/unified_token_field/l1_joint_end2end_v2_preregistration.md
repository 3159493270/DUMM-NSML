# 预注册 · v5 联合训练 v2：可训练 v10 + 软 atom field，1200 steps

日期：2026-12-23（运行前写定）
背景：v1（joint，300 steps）read/write 均值 .235/.2117，失败；冻结 v10 的 soft-token 诊断 v2 在 1200 steps 3 seeds 全 1.0/1.0（已跑 `l1_joint_end2end_frozen_v2.py`），说明软 token 通路本身可学，v1 很可能是预算不足。
本版只改训练预算：同 joint v1（v10 可训练 + field + soft token；raw 数字/图形；N=4；3 seeds 20263101/02/03；B=32；同 loss/lr）；**300→1200 steps**；判据不变（read/write 均值 >= .80 且每 seed >= .70；loss finite；reload exact）。v1 保留。
边界：最小 toy；不是 L1 学习、不是统一场主干、不是论文证据；不发布。失败照报。
