# 预注册 · 软 atom field 诊断 v2：冻结 v10，1200 steps

日期：2026-12-23（运行前写定）
背景：`l1_joint_end2end_frozen.py`（v10 冻结、软 token、field，300 steps）3 seeds read/write 均值 .300/.2633，失败；v1 保留。它和 v6 硬 token 1.0 的差别只有“软 token/300 steps”；先用预算排除“300 不够”。
本版只改训练预算：同冻结 v10、同软 token/field、同 N=4、同 3 seeds 20263101/02/03、同 lr、同 loss；**300→1200 steps**；判据不变（read/write 均值 >= .80 且每 seed >= .70；loss finite；reload exact）。
若 1200 仍失败：问题在 soft token/field 实现；若通过：v1 是预算不足。toy，不是 L1/统一场主干/论文证据；不发布。失败照报。
