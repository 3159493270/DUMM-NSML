# 语言喂料 v0（词典＋诗词＋散文/小说）

> 真实素材解析/候选抽取；**喂料不是相元**；没有把 3000 个候选直接写进相元原子表；没有训练模型；不发布。
> 用户口径：语言以词典字典＋散文诗词为喂料，从中拆原子；相元必须是不可再分割的基本规则/规律/法则/定理。

## 真实来源（均已落 manifest，含 sha256/bytes）
- **词典**：CC-CEDICT `cedict_1_0_ts_utf-8_mdbg.txt`（9.6 MB；125,621 条）
- **诗词**：`诗经_中文.txt`、`唐诗三百首_中文.txt`（Project Gutenberg，去版权头尾后提取）
- **散文/叙事**：`红楼梦_中文.txt`（Project Gutenberg，古白话叙事；不是现代散文，先当 prose feed）

## 产出（本目录）
| 文件 | 内容 | 规模 |
|---|---|---:|
| `cedict_entries.jsonl.gz` | 词典条目（traditional/simplified/pinyin/definitions） | 125,621 条，4.47 MB |
| `poetry_lines.jsonl` | 诗经/唐诗行级 feed（source/line/text/chars） | 7,703 行，766 KB |
| `prose_lines.jsonl.gz` | 红楼梦行级 feed（source/text） | 27,793 行，1.21 MB |
| `char_inventory.json` | 全素材汉字频次表（只计字形，不定义义项） | 14,205 个不同汉字，647 KB |
| `language_unit_candidates.jsonl` | 字形候选（排除已有 20 个种子，取前 3000 个） | 3,000 候选；`atomic_claim=needs_review` |
| `feed_manifest.json` / `language_feed_results.json` | 来源、哈希、统计、边界说明 | — |

## 统计
- 词典 125,621 条；词典 headword 不同汉字 14,171
- 诗词 7,703 行；诗词不同汉字 3,961
- 散文/小说 27,793 行；不同汉字 4,268
- 全素材不同汉字 14,205；已有语言原子种子字形 20；新增字形候选 3,000
- 解析耗时 2.5 s

## 拼音音段候选（从词典 pinyin 拆）
- 脚本：`build_phonology.py`；产物：`phonology_inventory.json`、`language_phonology_atoms.jsonl`
- CC-CEDICT 125,621 条 → 323,907 个音节；声母 23 / 韵母 38 / 声调 5，共 **66 个音段候选**（`needs_review`，未并入原子表）
- bad pinyin 829 个（未能按 `声母+韵母+1..5` 规则解析，单独记录）；候选来源为 CEDICT pinyin，不是语言规则全量。

## 字节级下一字节训练 v0（真实语言喂料）
- 预注册：`language_feed_ntp_preregistration.md`；代码：`language_feed_ntp_train.py`；结果：`language_feed_ntp_results.json`。
- 数据：CC-CEDICT 前 5,000 条 + 诗经/唐诗 7,703 行 + 红楼梦 27,793 行；train 36,445 行 / holdout 4,051 行；固定评测 500 行；UTF-8 字节 token、seq 64、统一场；无 caption/教师。
- 3 seeds × 800 步结果：
  - holdout next-byte acc **0.21786 / 0.21826 / 0.21368**，均值 **0.2166**
  - holdout NLL **3.06781 / 3.03338 / 3.07485**，均值 **3.05868**
  - unigram 基线 acc **.01842**、NLL **5.29018**
  - 预注册线（acc >= 基线 + .05）→ **passed=true**；73.3 s；训练 loss 约 7.5→2.5
- **边界**：只是字节级下一字节训练 smoke，不是词义/句法/理解，不是 T2/T3/T4/T5/能力/整车；训练 loss 与 holdout 仍有差距；不发布。

## 严格边界
1. **词典条目、诗句、散文句子是喂料/世面，不是相元**；不能把整条词典/整篇诗文当相元。
2. `language_unit_candidates.jsonl` 是**字形候选**，`atomic_claim=needs_review`；还没并入 `language_atoms.jsonl` 的验证表；单字是字形最小单位，不代表义项/语法规则已拆完。
3. 词义、句法、平仄、押韵、对仗等**语言规则原子**尚未从这些喂料中系统拆出；下一步要从词典/诗律中拆成不可再分割的规则候选并逐条来源核验。
4. 没有把喂料塞进权重，没有训练语言模型；没有发布。
5. 许可：CC-CEDICT 引用其条款（MDBG）；Gutenberg 文本公有领域；发布前需再核许可与署名。
