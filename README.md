# DUMM · NSML · 小家伙

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25595729.svg)](https://doi.org/10.5281/zenodo.25595729)
[![License: Apache-2.0](https://img.shields.io/badge/code-Apache%202.0-blue.svg)](LICENSE)
[![Paper: CC BY 4.0](https://img.shields.io/badge/paper-CC%20BY%204.0-lightgrey.svg)](PAPER_LICENSE.md)
[![Status: FROZEN](https://img.shields.io/badge/status-FROZEN%202026--12--24-black.svg)](docs/FROZEN.md)

**小家伙 / NSML 模态 / DUMM 的前半段研究占位与公开研究仓库。**

- **论文（前半段占位 · 公开预印本 v1 · 冻结版）：** [10.5281/zenodo.25595729](https://doi.org/10.5281/zenodo.25595729) · [Zenodo 记录](https://zenodo.org/record/25595729)
- **仓库：** <https://github.com/3159493270/DUMM-NSML>
- **状态：** 2026-12-24 研发主线**阶段性冻结**；停止新训练、新实验；先公开前半段研究占位；只做公开验证、复现、审计与社区研究。
- **入队：** 先过硬验证门槛；见 [JOIN_TEAM.md](JOIN_TEAM.md)。

> **这不是一个已完成的模型，也不是一次成功的模型发布，更不是终稿。**
> 这是把 toy 级部件、负结果、未解矛盾和未完成项摊开的**前半段研究占位版**；后半段待项目条件恢复后继续。我们邀请外部研究者从验证开始加入，而不是从口号开始。

---

## 先说边界

| 项 | 现在是什么 |
|---|---|
| 论文 | 已公开冻结预印本 v1（DOI 10.5281/zenodo.25595729）；**未经同行评议**，原内部审稿意见为「大修」 |
| 主线 | 2026-12-24 阶段性冻结；先发前半段研究占位；本仓库不重启原训练线 |
| 20M | 有 20M 试验底盘（T3UQVec 26.8M 参数）；**不是 v5 统一场整车**；持久 `field_ids` / NSML 模态读写闭环未接 |
| 统一 token 场 | 有 toy 结构与 forward/smoke；不是 20M 主车，不是能力证明 |
| 规则场 | 六场规则场/状态摘要卷 v0 有雏形；**raw 学习回路未通、独立 raw 卷未建** |
| 相元 | 253 条**候选**原子表只过结构校验（来源 verified=0）；**没有学成相元** |
| 动态神经元/慢循环 | 硬 grow/prune 无增益；软门控只是 exploratory；T4 完整未过 |
| 出厂 | 无 20M+ 整车、无面板真互动、无干净出厂包、无正式签名 |
| 发布 | 只有这篇冻结预印本与这个公开仓库；**不宣称已投稿、已接收、已学会相元、AGI** |

完整冻结说明见 [docs/FROZEN.md](docs/FROZEN.md)；原始盘点见 [docs/ASSET_INVENTORY.md](docs/ASSET_INVENTORY.md)。

---

## 这个项目在说什么

**DUMM** 是目标模型类型：动态权重、统一原生多模态、含 NSML 记忆模态。**R·E循环架构**是架构名；**小家伙**是本体名；**NSML 模态**是模型内部的统一 token 场/工作场；**NSML 本体**是外部只增账本。它们不是一个东西，也不能互相冒充。

本仓库冻结的是论文 v2 审后稿与 v5 方向的第一批 toy 证据。正文里能看到：

- 统一 token 场为何必须是一个场（不是 8-token 页表、不是分模态独立库）；
- 相元 / Phasatom 的当前定义与「静态相元 vs 后天相元」的未解存放矛盾；
- T2/T3/T4/T5 的 toy 结果与失败，不粉饰；
- 为什么「six-field state-summary v0」不算原始反馈学习，也不该拿考分当训练信号；
- 为什么 **现在不是继续加训练量**，而是需要外部验证与新研究路线。

**这次公开的是前半段研究占位版：阶段性冻结，不是项目结论，也不是终稿；后半段待项目条件恢复后继续。** 我们先交出证据、验证门槛和团队入口。

---

## 仓库地图

| 路径 | 内容 |
|---|---|
| [paper/](paper/) | 公开预印本 PDF/Markdown、发布说明 |
| [审稿/](审稿/) | 内部审稿意见与作者回应（历史记录；大修） |
| [证据/](证据/) | 证据清单、T3/T4/T5 结论、NSML 三层口径、审计附录说明 |
| [evidence/](evidence/) | 2026-12-23 审计材料包 zip（原始完整附录） |
| [架构图/](架构图/) | DUMM 架构图 SVG + 说明 |
| [身份/](身份/) | 身份层设计、模型类型、逆向警告、Ed25519 原型自测（未正式签名） |
| [理念主张/](理念主张/) | 论文 §13 对应的原话卷 |
| [src/unified_token_field/](src/unified_token_field/) | 统一场原型、三模态/toy 代码、六场规则场脚本、结果 JSON |
| [src/test_chassis_20m_seed2/](src/test_chassis_20m_seed2/) | 20M 试验底盘：整车入口、NSML 原型页表、手/刹车、测试面板、六场卷子 |
| [src/atoms/](src/atoms/) | 253 条候选相元表与结构校验 |
| [src/legacy_core/](src/legacy_core/) | T2–T5 / 旧线 Python 代码（历史，不是主车保证） |
| [verify/](verify/) | 自动验证门槛、expected 值、入队验证任务模板 |
| [docs/](docs/) | 冻结说明、盘点、课程清单、公开路线 |
| [JOIN_TEAM.md](JOIN_TEAM.md) | 验证门槛与入队规则 |
| [RESEARCH_AGENDA.md](RESEARCH_AGENDA.md) | 现在最值得外部研究者接手的开放问题 |

---

## 5 分钟自检（复现门）

```bash
python -m pip install -r requirements.txt
python verify/run_gate.py
```

期望看到 `PASS` 并生成 `gate_report.json`。它检查：

1. 冻结材料哈希（论文 PDF/MD、核心场代码、候选原子表）；
2. 论文/发布标记；
3. 253 条候选原子表的结构校验（**只证明结构，不证明来源/完备/已学会**）；
4. 统一 token 场 `UnifiedTokenField` 与 `FieldModel` 的 toy forward/save/load smoke；
5. 核心源文件可编译；
6. repo 关键文件完整性。

> 这只是**复现/打包门**，不是能力考试，更不是相元考试。真正的「研究门」见 [JOIN_TEAM.md](JOIN_TEAM.md)。

---

## 入队：通过验证就加入

我们不看头衔、学历、流量。我们看**可复现的产出**。

1. **Gate 1（自动复现门）**：按上面的命令跑通 `verify/run_gate.py`，把结果与 commit 提交到 `join-team` issue。
2. **Gate 2（研究门）**：完成一件可验证的研究工作——
   - 独立复现论文中的一项声明（新 seeds/新环境/新数据划分，允许负结果）；或
   - 给出可复现的反例/审计/边界修正；或
   - 提交一个新的验证任务或测试，能抓住真实的失败模式；或
   - 针对 [RESEARCH_AGENDA.md](RESEARCH_AGENDA.md) 的开放问题给出可检验方案或结果。
3. 维护者用**未公开的新 seeds / 变体**复核（防止背答案）；复核通过 → 邀请为仓库协作成员，列入 [TEAM.md](TEAM.md)。

通过即加入。**通不过不丢人，改一改再来；伪造、抄答案、藏负结果、绕验证的，永久出局。**

细则、禁止项、评审时限见 [JOIN_TEAM.md](JOIN_TEAM.md)。

---

## 开源许可

- **代码**（`src/`、`verify/`、`.github/` 等）：[Apache License 2.0](LICENSE)
- **论文与文档**（`paper/`、`审稿/`、`证据/`、`docs/`、根目录说明文字）：[CC BY 4.0](PAPER_LICENSE.md)

引用请用 Zenodo DOI：`10.5281/zenodo.25595729`，并同时标注 GitHub 仓库。参见 [CITATION.cff](CITATION.cff)。

---

## 一句话

**我们不再用「继续训练」掩盖进展问题；把冻结版本、失败证据和验证门槛交出来，让能做出可复现结果的人加入。**
