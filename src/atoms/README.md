# 相元 · 原子表 v2（种子版，不是全量）

> 定义（用户 2026-12-24 更正）：**相元 = 不可再分割的基本定理、基本法则、基本规律、基本规则**。  
> 数字/算符是最小按键，也算原子；整条复合规则、课程条目、整篇知识、案例、散文诗词本身 **不算相元**。  
> 本目录是第一批可校验的**原子种子表**，不是“数学全量到前沿”的完成；覆盖缺口在 `coverage_math.json` 里逐项标未完成。

## 文件

| 文件 | 内容 | 数量 |
|---|---|---:|
| `math_atoms.jsonl` | 数学最小符号/算符 + 原子法则/推理规则（含少量前沿候选，待拆/待审） | 68 |
| `math_atoms_ext3.jsonl` | 2026-12-24 新增 10 条缺失领域候选（线代/概率/图论/组合/信息/优化/表示论）；全部 needs_review、来源待核 | 10 |
| `language_atoms.jsonl` | 最小字形单位 + 候选语言规则；词典/散文/诗词是用料，不是相元 | 30 |
| `multimodal_atoms.jsonl` | 视觉/图形/音频/视频的原生最小单位（**不来自文字描述**，均为候选） | 20 |
| `coverage_math.json` | 数学 12 个领域覆盖台账；seed/partial/not_started/frontier_candidate；**未完成** | 12 领域 |
| `feeds.json` | 喂料清单：词典/字典/散文/诗词、原始像素/图形命令/波形/视频帧；不混作相元 | — |
| `validate_atoms.py` / `validation_results.json` | 结构校验：atomic=true、不可拆、id 唯一、kind/status 合法；**不证明数学完备/前沿正确** | 118/118 通过（base 三文件） |
| `music_atoms.jsonl` | 音乐原生单位候选（pitch/onset/duration/timbre）+ 4 条乐理规则候选；全部来源待核 | 8 |
| `validate_atoms_full.py` / `validation_full_results.json` | 全 253 文件结构校验；仅形状/原子标记，**不证明来源或完备** | 253/253 通过（errors=[]） |

> **2026-12-24 审计更正**：上表的 118 只是三个 base 文件的旧计数；实际加载的完整文件为 **math 129**（68+30+21+10 ext3）、**language 96**（30+66 音系）、**multimodal 20**、**music 8**（4 单位 + 4 规则候选），合计 **253**。其中 ext3 的 10 条是新增缺失领域候选，全部 needs_review、来源待核；`validation_results.json` 的 118/118 只覆盖 base 三文件。253 条 source 仍全部 pending/needs_review；不是数学全量，不是相元完成。详见 `coverage_math_v4.json`。

## 严格口径

- 每行一个原子：`atomic: true`，`can_split_into: []`。
- 数学：数字/算符是最小按键；定律/推理规则是原子；`frontier_candidate` 只是候选，**必须先拆/审**，不能当已完成。
- 语言：`grapheme` 是字形最小单位；`rule` 中有 5 条标 `needs_review`（平仄/押韵/对仗/起承转合/字义对应）；整篇散文/诗词是语料/案例，不叫相元。
- 多模态：全部标 `candidate`；无文字 caption；码本/量化器尚未定稿。
- 当前通过的是**表结构与原子标记校验**，不是“相元已经全量”或“已入权重”。

## 明确没做完

1. 数学只覆盖算术/初等代数、部分逻辑/分析/抽象代数/拓扑/范畴的种子与候选；**数论、线性代数、概率统计、微分方程、复分析/泛函分析、代数几何等大多未开始**。
2. 前沿数学只放了少量候选（极限/导数/积分/群/拓扑/范畴）；**未逐条来源核验**，不得称“全量到前沿”。
3. 语言只放字/规则种子；词典/散文/诗词 feed 已在 `language_feed_v0/` 接入（CC-CEDICT 125,621 条；《红楼梦》27,793 行；诗词 7,703 行；见 `feeds.json` 与 `language_feed_ntp_results.json` 的 byte-level NTP smoke），但**尚未拆成经审相元**，未拆字义/义项/语法体系。
4. 多模态只有最小单位目录；**没有码本、没有量化器、没有原生 tokenizer 训练**。
5. 全部未训练、未入权重；下一阶段与 `unified_token_field_v0` 一起做统一场最小原型。

约束：不发布、不吹完成、不把 not_started 写成已完成。
