# 预注册 · T4s 动态神经元软门控对照（1 seed exploratory）

日期：2026-12-24（运行前写定）
背景：用户指出动态神经元失败因**硬机制遗忘**（硬剪/硬删把已学单元/连接物理移除）；T4h 是硬 prune（dyn_active=False）。本测试把硬 prune 改成软门控：不删结构，`dyn_gate[take] *= 0.25`，act 乘 gate；其余同 T4h（353k T3a + dyn H0=32、grow 2、4 阶段 A/B/C/D、2000 步、无 slow replay；seed 20261401）。
判据：exploratory，仅比较同 seed 的 A/B/C/D 与 T4h；不设“通过”线；若软门控没有改善，也照报；不是完整 T4/T5/6.8M，不是论文主证据，不发布。
