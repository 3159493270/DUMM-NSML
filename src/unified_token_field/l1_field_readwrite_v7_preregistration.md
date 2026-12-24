# 预注册 · L1 原子统一场 read/write v7（fast/slow 消融：关闭动态突触）

日期：2026-12-23（运行前写定）
背景：v6 变 N 训练在 40/42 池上 3 seeds N=2/4/6 过线（N=6 .995）；但 v6 同时用了 normalized fast/slow，不知道动态突触是否真的在贡献，还是静态权重就够；论文需要消融。
本版：同 v6（同 v10 冻结、同池、同模型、同 3 seeds、1200 steps、vari-N batch）；**关闭 fast/slow 更新与使用**（`fast_update`/`slow_replay` 不调用，fast/slow 保持 0）；其余全部相同；判据不变（v6 的 N=4/N=2/6 阈值；无 NaN；reload exact）。
边界：toy；不是 L1 学习、不是统一场主干、不是论文证据；如果静态也过线，就说明当前动态突触没有可见收益；不发布。失败照报。
