# 预注册 · joint 端到端修复：先冻结学生 600 步，再解冻 600 步

日期：2026-12-23（运行前写定）
背景：joint v1（300 steps）和 v2（1200 steps）都失败（v2 read .265 / write .2483）；冻结 v10 的软 token 1200 步 1.0。说明“学生一开始就参与联合更新”会破坏软 token 学习。v1/v2 保留。
本版只改联合训练日程：同 v2（v10+field，软 token，N=4，3 seeds，B=32，同 lr/loss，1200 steps）；**前 600 步冻结 v10 学生（eval，requires_grad=False），只训 field；第 601 步起解冻 v10，学生+field 联合训练 600 步**；判据不变（read/write 均值 >= .80 且每 seed >= .70；loss finite；reload exact）。
边界：toy；不是 L1/统一场主干/论文证据；不发布。失败照报。
