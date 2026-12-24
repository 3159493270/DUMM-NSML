# 预注册 · joint 端到端课程：算符 key → 图形 value（可训练学生 + field，冻结 600/解冻 600）

日期：2026-12-23（运行前写定）
背景：joint curriculum（数字 key / 图形 value，冻结 600 再解冻 600）已 3 seeds 1.0；现在把 key 从数字换成 5 个算符，value 仍 6 个图形，开始把端到端软 token 课程扩到“算符”这一原子族。
本版：3 seeds 20263101/02/03；`JointL1FieldModel` 的 key head 用 operator（head=1，5类），value head 用 graphic（head=6，6类）；N=4；B=32；1200 steps；前 600 冻结 v10，后 600 解冻；同 loss/lr；判据 read/write 均值 >= .80 且每 seed >= .70；loss finite；reload exact。
边界：toy；只算符→图形；不是 L1 全过、不是统一场主干、不是论文证据；不发布。失败照报。
