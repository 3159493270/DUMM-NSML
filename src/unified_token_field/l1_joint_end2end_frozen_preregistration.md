# 预注册 · 联合训练失败诊断：v10 冻结 + 软 atom 的 field read/write

日期：2026-12-23（运行前写定）
背景：`l1_joint_end2end.py`（v10 可训练 + soft token + field）300 steps 3 seeds read/write 均值 .235/.2117，没过；v1 保留。需要区分：是“联合优化坏了”，还是“soft atom token 本身没接对/field 读不了软 token”。
本版只改一件事：**v10 学生冻结**（`requires_grad=False`，eval），field 仍训练；其余同 v1（同 raw 数字/图形、同 N=4、同 3 seeds 20263101/02/03、300 steps、B=32、同 soft token/field/loss）；判据 read/write 均值 >= .80 且每 seed >= .70；loss finite；reload exact。
若冻结后也失败：问题在 soft token/field 这条实现，不是联合训练；若冻结后通过：问题在联合更新。toy，不是 L1/统一场主干/论文证据；不发布。失败照报。
