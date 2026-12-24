# 预注册 · 语言喂料字节级下一字节训练 v0

日期：2026-12-23（运行前写定）
目的：把真实词典/诗词/小说喂料真正接进统一场做一次**语言训练**（不是只解析统计）；不宣称理解/能力；v5 记忆读/写仍是后续。
数据（真实来源）：
- 词典：CC-CEDICT 前 5,000 条，格式 `simplified + 空格 + definitions`（英文释义，截断 80 字）；
- 诗词：`poetry_lines.jsonl`（诗经/唐诗 7,703 行）；
- 小说：`prose_lines.jsonl.gz`（红楼梦 27,793 行）。
按来源每 10 行取 1 行做固定 holdout，其余训练；文本 UTF-8 字节作 token（text modality，0..255），统一场；seq_len 64，pad=0，ignore pad；无 caption/教师。
模型：`FieldModel`（共享 token embedding + modality embedding + 1 层 GRU，d=48，188,272 参数）。
训练：3 seeds 20261501/02/03；800 步；batch 32；Adam 1e-3；clip 1.0；cross-entropy on shifted bytes。
评测：固定 holdout 前 500 行；报告 next-byte accuracy 与 NLL；基线 = unigram（训练集最常见字节，固定预测）的 accuracy/NLL。
通过判据：3 seed 平均 holdout accuracy >= unigram accuracy + .05；无 NaN。
边界：只是真实喂料的字节级训练 smoke；不是词/句义理解，不是完整 T2/T3/T4/T5，不是能力/整车；不发布。失败照报。
