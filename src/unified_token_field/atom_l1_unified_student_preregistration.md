# 预注册 · L1 统一学生（一个共享 CNN 多任务头）与家教卷诊断

日期：2026-12-23（运行前写定）
目的：把之前分散的 L1 片段，先做成**一个共享主干、多任务头的学生模型**（不是统一场主干，也不是完整 L1），再让它在同一次运行里做 L1 片段卷（Q1A/B、Q2–Q11；Q12 是文字判断，不由视觉学生答）。
数据：digit 8×8→32×32 (sklearn digits，70/30)；operator 渲染 (训练 Arial/Times/Calibri、留出 Consolas/Segoe UI，600/400)；language 20 字形渲染 (训练 msyh/simsun/simhei、留出 deng/simkai，1800/1200，4 个标签头：grapheme/initial/final/tone)；graphic 合成 6 类 (840/360)。无 caption/教师。
模型：`L1UnifiedStudent`：共享 CNN（Conv16→pool→Conv32→pool→FC128），7 个头（digit 10、operator 5、grapheme 20、initial 14、final 12、tone 5、graphic 6）；独立学生，不是统一场主干。
训练：3 seeds 20262871/72/73；100 epochs；batch 64；Adam .001；每 batch 对所有任务求和 loss。
判据（仅 L1 片段）：digit>=.90；operator>=.90；grapheme>=.85；initial>=.85；final>=.85；tone>=.85；graphic>=.90；全部每 seed 也要过；无 NaN。
边界：它不是统一场主干，不是完整 L1，不含数学定理/语法/词义/重建；Q12 不由本学生回答；考卷不回流；不发布。失败照报。
