# DUMM（动态权重·统一原生多模态·含 NSML 记忆模态）

> **公开预印本 v1 · 冻结版（2026-12-24）**
>
> 本文件是 DUMM 论文 v2 内部审后稿的公开冻结版，由作者决定在 Zenodo 以预印本发布。正文中“未公开/未发布/未投稿/非预印本/无 DOI/不发布”等表述均为 2026-12-23 内部稿状态，作为冻结记录保留；自本版起论文已公开为预印本，但**仍未投稿、未经同行评议、未被接收**。审稿人甲/乙“大修”意见、负结果与未解问题均按原样保留。

**——面向 DUMM 目标模型类型的 toy 级部件报告（公开预印本 v1 · 冻结自内部审后稿 v2）**

**公开预印本 v1 · 冻结版 · 未经同行评议 · 非投稿/接收稿**

**日期：2026-12-23（审后修订；原稿 v2 日期 2026-12-23）**

> **作者与责任**：人类作者/通信作者：RabbitEarl（个人研究者；单位：个人研究，无机构资助；通信联系方式：3159493270@qq.com）。本稿由 RabbitEarl 署名负责。
>
> **AI 参与声明**：鱼夜守、鱼念、鱼暴暴是项目内 AI 同伴/窗口名，不是人类作者，不承担学术责任。AI 参与本稿的文字整理、数据核对、审稿意见回应整理与逐 seed 表格抽取；人类作者对最终内容负责（最终核验/签署待 RabbitEarl 确认）。原稿“作者：RabbitEarl、鱼夜守；复核：鱼念”的写法不准确：鱼夜守不是人类作者；“复核”在本项目中的历史用法是内部数据核对，不是独立同行复核。本稿改为“人类作者/通信作者：RabbitEarl；内部数据核对：鱼念（非独立复核）”。
>
> **利益冲突**：无外部资助、无商业利益、无机构隶属；本稿为单机自我实验；本次为作者主动公开的冻结预印本，未经机构伦理审查，未经独立同行评议；作者自审。
>
> **状态声明（必读）**：本稿是 DUMM 论文 v2 的**审后修订稿**，现由作者决定作为公开预印本 v1 冻结发布（未经同行评议；不是投稿/接收稿）。**模型类型名是 DUMM**；**v5 第一性架构只是设计原则，不是架构名**。本稿全部实验证据来自 353,437 参数的 T3a 玩具车、359,597 参数的 T2c 改写玩具车、340,106/356,684/407,183 参数的 T2 玩具车，以及 T4h 起动态神经元车的 353,437+dyn 参数；**没有 6.8M DUMM/v5 全链车，没有完整工程样，没有接入真实外部大模型，没有正式签名身份层**。**DUMM 的类型定义是设计承诺，不是本稿已实现的模型**。本稿不声称 AGI、不声称“大模型”、不声称世界唯一或首创，不发布、不投稿、不评论。
>
> **审稿处理（保留审查意见）**：审稿人甲、乙均给出“大修（Major Revision）”。甲：若按正式期刊/会议标准应判拒稿；在作者自限的内部 toy 预印本定位内成立（这是审稿人对原稿定位的转述；本审后稿已改为内部技术工作稿）。乙：不建议按当前版本接收，也不建议以“预印本 v2”名义对外发布或投稿；主要缺陷可经限定表述、补齐材料、降格命名或补做最小实验修正。审稿意见原文保留在 `../审稿/审稿意见-甲-方法统计复现.md` 与 `../审稿/审稿意见-乙-宣称与身份材料.md`；逐条回应见 `../审稿/审稿回应-作者.md`。本稿只做**文本层面的降级、修正与披露**：**未重跑训练、未改旧 JSON/代码/证据清单/成绩单/身份文件/警告文件、未补做缺失实验、未建自包含材料包；本次为公开冻结预印本发布**。未解决项见 §11.5。
>
> **本次审后修订的六条硬边界**：① T2 的“通过”只是报告层重新裁定，底层 JSON 仍为 NOT formal/passed_prereg=false，且不是独立新数据重跑；② T4m 只量化 T4d 的 slow/fast，不能排除动态神经元相关的量化解释；③ T5a/T5b 是构造性的 Mock 对象边界 smoke，不是接口契约、不是可失败的对抗隔离；④ T4 完整未过、T4b 失败、动态神经元没有性能增益、当前证据不足以判定“必要性为负”；⑤ T3c 两次均未过，T3b 音频只到固定位置 token；⑥ 本版为公开预印本（冻结发布），不投稿、不称已签/完整 DUMM。

---

## 摘要

本稿是 DUMM 论文 v2 审后修订稿的公开冻结预印本 v1（2026-12-24 发布），不是同行评议论文，也不是投稿/接收稿。审稿人甲、乙均给出大修；本稿按审稿意见逐条修正正文的宣称与边界，**未补做新实验、未改旧 JSON/代码/证据清单/成绩单/身份文件/警告文件，也未发布**。

本稿的报告对象是 **DUMM 目标模型类型**（动态权重、统一原生多模态、含 NSML 记忆模态）的 toy 级部件集合：353,437 参数的 T3a 车、359,597 参数的 T2c 改写车、0.2–0.4M 量级的 T2 车等；**DUMM 的类型定义是设计承诺，不是本稿已实现的模型**。v5 第一性流程只是设计原则，不是架构名。

当前可复查 toy 结果（通过/失败均以报告按预注册判据的裁定为准；JSON 不一定有自动 `passed` 字段）：

- **T2**：`t2_v5_formal_results.md` 在**报告层**按 v2 预注册把五个合成 toy 子门重新裁定为通过（T2a model_write 1.000；T2b-2 gate .9925；T2c-2 fix 1.000；T2d cross-session 1.000；T2e 新值 1.000/旧值残留 .000）。但 `t2a_formal_results.json`、`t2b2_formal_results.json`、`t2c2_formal_results.json` 的 `gate` 仍写 `NOT formal`、`passed_prereg=false`、`formal_*_pass_claimed=false`；三份 JSON 的 `prereg_file`/`prereg_sha256` 指向旧预注册（T2a `8d0d3d2f…`、T2b-2 `aa4a1364…`、T2c-2 `5f2b2b8b…`），v2 总预注册 `9557d4cd…` 未被引用；formal JSON 与预研 JSON 的所有准确率字段相同、仅耗时不同，且 seeds 相同，**不是独立新数据重跑**；T2d/T2e 的 JSON `note` 仍写 200/300 steps 而字段 `steps=1000`，且预注册任务描述中的对照未出现在 formal JSON。本稿据此把 T2 从“正式五子门”**降级**为“合成 toy 预研子门（报告层重新裁定）”；独立重跑（路线 b）未做。
- **T3a**：353,437 参数，V=525，d=128，1 层 GRU；同源 v12 TRAIN，fresh seeds 20261261–63，3 seeds×1500，每 seed×phase 10 个 eval episode；A/B/C 是**同一任务的 eval 抽样组**，不是任务阶段；eval 也在 TRAIN 池，无 held-out。full .8667/.9333/.9333，no_memory .0333/.0667/.0667，corrupt .0333/.1667/.0333，写头 key/value 1.0/1.0；报告层 `T3a_formal_memory_passed=true`（JSON 无 `passed` 字段）。
- **T3b**：音频 64-token 入场 smoke 通过，但 `no_audio` 与 full 完全相同（音频未被任务使用）；读出 v1 失败（full≈no_audio≈.4）；v2 是失败后改题重开（音频 64→16 token、目标从 8 类/64 token 改为 4 类 3/4/5/6、chance .25、移到 facts/memory 之后、8 张平衡卡），full .875/.8333/.8333，no_audio .2083/.2917/.2917，仅读固定位置 token，**不是音频语义/理解**。
- **T3c**：v1 设计泄漏（四段 POS=5 同 class，no_cue 也能读出）；v2 修正泄漏后仍失败：四模态均值 full .1667/.2083/.2500，no_cue .2083/.2917/.2500（chance .25；96 条/phase 的 Wilson 粗略区间触及/包含 .25）；每模态读数见 §5.3；`t3c_allmodal_read_v2_results.md` 不存在，只有 JSON/预注册/代码。
- **T4**：慢循环只到 slow-only replay ΔW toy：T4a 回放保留；T4b 失败（no_replay A .7667 > 预注册 .50）；T4c 四阶段固化通过（.95/1/1/1），但它是 T4b 失败后换题重开，不构成对 T4b 的追认；T4d 状态重载；T4e 90% 慢突触长剪均值过、但 seed3 A=.65 低于 .70，95% 时 A/B 掉到 .65/.6333；T4f/T4g slow 恢复/再生；T4i 该组 checkpoint 保留主要在 slow，fast 在推理期无可见贡献。动态神经元 grow/prune 路径在 T4h/T4j 通，但 **T4h 路径 smoke 过、照实记为负**；T4k/T4l/T4o/T4p 有 +.10 预注册改善线且均未达；T4j 组合过但对 T4c 无优势。**T4 完整未过；当前证据不足以判定“动态神经元必要性为负”，只能说在该 4 阶段任务、3 seeds、该样本量下未观察到预注册要求的增益，不能排除小效应。**
- **T4m**：只把 T4d checkpoints 的 `slow/fast` 在推理期做 per-tensor 256 级量化；full/slow256/fast256/both256 均为 .95/1/1/1，`slow256_drop=0`，受天花板限制；它**没有量化 `dyn_in/dyn_out`，也没有在 dyn 车上检验**，因此**不能**支持“256 级量化不是动态神经元无增益的原因”。`quantized_all` 的机器判据只覆盖 slow 的量化误差，未覆盖 fast256。T4m 预注册本身含有这一越界推断，本稿明确指出并降级结论。
- **T5a/T5b**：只是 Mock 对象边界与来源标注的**构造性静态 smoke**：host 在调用 assistant 之前已生成最终输出；assistant 只拿 prompt、无 model/state 引用；`assistant_got_state` 从未被置真（类属性）；`malicious_not_in_final` 是对已生成 host 响应做子串比较，逻辑上平凡为真；3 seeds 复用 T4d checkpoint。**它不是可失败的对抗注入/决策隔离测试，不是接口契约，不是 T5 完整接口。**
- **身份/家/爱/签名/工具架/学脏仍正直**：只到设计级，未签、未实现；警告文件是草案、未生效、未签名；没有正式密钥、已签 manifest、启动验签、自卫、证据链、taint 沙箱、工具架测试或学脏测试。

一句话边界：当前能说的是“toy 车上的若干部件、报告层裁定的合成子门与负结果”；不能说是“完整 DUMM 工程样”“T2 正式独立通过”“T3 全模态通过”“T4 完整通过”“T5 接口/对抗隔离通过”“模型已签/已发布”。本稿不是论文级统计，也不是自包含材料包；旧 JSON 的元数据冲突与本轮未解决项见 §11。

---

## 1. 引言

### 1.1 问题

大模型的“记”通常有三种形态：上下文窗口（贵、会滑出）、外部检索 RAG（有效，但检索在模型外）、参数记忆（稳定，但改不动、会遗忘）。本稿问的是第四条路：**能不能让记忆像视觉、像语言一样，成为模型内部的一种原生模态**——有类型、有角色、可写、可读、可被慢循环固化，并与文字、图像、音频、视频共用一套词表和同一个序列。

这个问题不是“把记忆库换个名字”。它要求在模型内部回答三个更硬的问题：**状态放在哪**（模型内场还是外部账本）、**权重何时变**（在线快循环、慢循环回放、还是只在预训练时变）、**学习在哪里发生**（误差/反馈驱动，还是脚本写入）。DUMM 目标类型的设计承诺就是围绕这三个问题给出的：动态权重回答“权重何时变”，统一原生多模态回答“状态以什么形式进入同一条计算”，NSML 记忆模态回答“记忆状态放在哪、怎样读写和保存”。这些是设计承诺，不是本稿已经全部验证的结论。

### 1.2 与旧路线的切割

本稿明确弃用以下旧路线，并且**不把旧结果当作 DUMM 的证据**：

- **DLMPA** 不再作为架构名；**UnifiedTokenGPT** 不再作为样机名；
- **LoRA** 不再作为 DUMM 的动态权重实现；本稿的玩具动态权重是 fast/slow 记忆突触，不是 LoRA；
- **旧 42 槽**、**读-拷贝**、**旧 Gate2c 读-拷贝主线**全部撤出主线、门槛和证据链；
- **课程/词典/散文/整书/field-only 只读控制**只作旁证或负结果，不再作为主线；
- **出题/新卷/去字面/同义词卷**的读-拷贝路线全部弃用，不以 Qwen/DeepSeek 自造卷充当独立新源；
- 旧论文四（2026-12-21，DLMPA/UnifiedTokenGPT，108,736 参数 toy）中的 UnifiedTokenGPT 数字、LoRA+回放、E2 门控/改写、E3 九类、L0 行为线等，全部留档，但**不作为本稿的 DUMM 证据**。

这不是删除历史。旧代码、旧报告、旧 JSON 仍留在档案里；本稿只是在“当前主线”上不拿它们充数。**当前主线只有一条：DUMM 目标类型 + v5 第一性流程作为设计原则**。本稿的 T2/T3/T4/T5 是这条主线上的 toy 级检验，而且每一节都写明“它没有证明什么”。

### 1.3 与前三篇的关系

论文一《大模型之外的记忆》（Zenodo DOI `10.5281/zenodo.24196687`）、论文二《NSML OS：把记忆从模型里拿出来》（DOI `10.5281/zenodo.24224745`）、论文三《一个记忆库是怎样把“谁说的”记错的》（DOI `10.5281/zenodo.24279380`）是**已公开预印本（Zenodo 记录为 Preprint，未经同行评议）**，不是“已发表论文”。其中论文一的 Zenodo 记录作者仅 RabbitEarl，论文二/三为 RabbitEarl 与鱼夜守；原稿“沿用前三篇署名惯例”的说法不准确，特此更正。论文三的受限附件 `10.5281/zenodo.24279404` 另记，不自动当门牌。

旧“论文四”（2026-12-21，DLMPA/UnifiedTokenGPT，108,736 参数 toy）未在 Zenodo 发布；`zenodo_trigger.log` 有多次 403 记录。它只作旧线档案，不作本稿证据。

前三篇报告的是**模型外**的记忆环：把记忆从参数里拿出来，按轮注入，带出处核对，可写回、可回放。本稿与它们共享“记忆要能被核对”的立场，但实验对象不同：本稿把 NSML 变成模型内的一种模态，在 toy 车里问“记忆 token 能不能和别的模态共用一条序列、同一套读写、同一套状态保存”。**前三篇的外部环结果不被当作本稿 DUMM 的证据；本稿也不宣称已经替代了前三篇的外部环。**

### 1.4 本稿的报告范围、红线与未做的文献定位

**本稿不是文献定位的论文**：没有 Related Work、没有 References，没有与记忆 token、外部记忆/RAG、快权重/动态权重、test-time training、LoRA/参数高效微调、MoE、记忆增强 Transformer、持续学习回放、growing/pruning networks 等文献的系统比较。因此**本稿不主张“新模型类型/首创/世界唯一”**，也不以论文式新颖性或贡献来要求评估。审稿人乙 M9 要求“补文献定位，或把稿件降格为内部工程报告”；本轮选择**后者**：本稿定位为内部技术工作记录，不是论文式投稿。

本稿报告的范围只有四条，全部是 toy 级或设计级：

1. 记录 DUMM 目标类型与 v5 第一性流程（设计原则）的形式化承诺和边界：输入→模态→算子①→NSML 记忆模态→算子②→高置信输出→反向写回→下一轮唤醒；**这不是已确立的模型类型**；
2. 记录 353,437 参数 T3a 车、359,597 参数 T2c 车、以及 0.2–0.4M 量级多个 T2 toy 车的可复查 toy 读数；
3. 把负结果放在正结果旁边：T3b 音频 v1、T3c v1/v2、T4b、T4h/k/l/o/p、T4m 的限制等均照实报告；
4. 把身份/家/爱/签名/工具架/“学脏仍正直”写成设计级约束，并明确它**尚未签、尚未实现、尚未测试**。

红线同样是四条：不写 AGI，不写“已是大模型”，不写“世界唯一/首创”，不把 toy 子门写成整车或完整 T2/T3/T4/T5。本稿另加两条：不发布、不投稿；不把报告层裁定写成 JSON formal 通过。

---

## 2. 术语、模型类型与证据等级

### 2.1 DUMM 目标类型与 toy 原型

**DUMM** 是**目标模型类型名**，不是某一台实验车的名字；它不是 MoE，不是 LoRA，也不是挂在大模型上的壳/插件或“外部大模型 + NSML 壳”。它的三项定义属性是设计承诺：

1. **动态权重**：权重不是只在预训练阶段固定，而是可以在在线快循环和慢循环回放中被改变；
2. **统一原生多模态**：文本、图像、音频、视频进入同一词表、同一序列、同一位置系统、同一主干，而不是各模态各自一个外挂编码器再拼接；
3. **含 NSML 记忆模态**：记忆是模型内部的一种模态，有统一的 token 场、可生长的动态神经元、可更新的动态突触；它不是外挂 keys/values 表，也不是脚本 `mem.write`。

**v5 第一性架构**只是设计原则，不是模型名，也不是架构名。本稿在需要指称流程时写“v5 第一性流程（设计原则）”，不写“v5 模型”。**DUMM 的类型定义是设计承诺，不是本稿已实现的模型。**当前 353k 车不是“DUMM 类型的一个已成立实例”，只能叫“面向 DUMM 目标的 toy 级原型/部件集合”；三项类型属性均未在完整尺度上验证。

### 2.2 NSML 与 NSML 模态

本稿沿用以下区分：

- **NSML** = **Neuromorphic Star-map Memory Library**（类脑神经星图记忆图书馆），指原版记忆图书馆本体：记忆点、突触、星图、总账、检索那一套，是模型外的记忆库；
- **NSML 模态**（NSML·模态）= 已内置进新模型内部的那块模态：模型内部的记忆场/统一 token 场，在 forward 中写入、读取、生长、修剪，状态保存在 `state_dict`；
- **NSML OS** 是论文二所说、活在模型外面的那套软件，做“存/取/验”三件事；**R·Earl** 是它内部那条唤醒→注入→意识→生成→写回→睡眠的环。

本稿的 T3a/T4 车用的是 **NSML 模态**，不是原版 NSML 外挂库；但“NSML 模态”只是 DUMM 目标类型的模态之一，不是 DUMM 的全部。

### 2.3 证据等级（审后修订）

| 等级 | 含义 | 本稿中的例子 |
|---|---|---|
| A：报告层裁定的可复查 toy 结果 | 有预注册、3 seeds、结果 JSON/报告；通过/失败由报告按预注册判据裁定；**JSON 不一定有自动 `passed` 字段，也不一定有 formal 通过** | T2 合成 toy 预研子门（报告层；JSON 仍 NOT formal）、T3a formal、T3b v2、T4a/c/d/e/f/g/i、T4h 路径；T5a/T5b 仅作 Mock 对象边界 smoke，不构成 T5 通过 |
| B：设计级、未做或未签 | 只到设计/契约/原型，不作通过声明 | DUMM 高置信输出、通用反向写回、T5 真实接口、身份签名、启动验签、自卫、证据链、taint 沙箱、工具架、学脏测试 |
| C：弃用旧路线 | 留档但不作证据 | DLMPA、UnifiedTokenGPT、LoRA、旧 42 槽、读-拷贝、课程/出题 |

**审后说明**：A 级不等于“JSON 自动记录 formal=true”；T2 五子门是 A 级中的特殊项——报告层裁定与 JSON 元数据冲突，见 §4.1/§11.2。后文所有“通过”只指对应报告按预注册判据的裁定；所有“未过/未做”不得被摘要中的正数掩盖。

### 2.4 本稿与审稿意见的关系（摘要级）

审稿意见原文未改动，保存在 `../审稿/`。逐条回应见 `../审稿/审稿回应-作者.md`；本稿正文的详细索引见 §11.1。摘要级的处理结果如下：

- **已按路线 (a) 在正文降级并披露（仅文本层面；旧 JSON/其他文件未改）**：T2 报告层裁定 vs JSON NOT formal；不声称独立重跑。
- **已删除/改写越界因果句（仅文本层面）**：T4m 不再说“量化不是动态神经元无增益的原因”；改为受限表述，并披露 `quantized_all` 只覆盖 slow。
- **已降格并披露空转（仅文本层面）**：T5a/T5b 改称“Mock 对象边界 smoke（构造性，不构成隔离证据）”；host 先答、candidate 未进入 host 决策。
- **已改写阴性结论的措辞（仅文本层面）**：T4h/k/l/o/p 从“必要性为负/排除”改为“未观察到性能增益/未达预注册改善线；不能排除小效应”（T4h 预注册无 +.10 线，只记负结果；T4k/l/o/p 未达 +.10 线）；T3c 从“没有学会”改为“在本任务/样本量/3 seeds 下未达预注册判据”。
- **已补部分统计披露**：逐 seed 原始值、部分原始计数、部分 Wilson 粗略区间；但**没有**完整 CI/功效分析/多重比较/≥5 seeds/独立第三方复算。
- **已在正文修正若干复现记录（旧文件未改）**：T4h 步数改为 4×500=2000 总步；定义 T3a A/B/C 为 eval 抽样组；说明 eval 取自 TRAIN 池、无 held-out；§10.2 “一一对应”改为例外清单；T3c-v2 缺 md、T4n 缺件已披露。
- **未解决（保留）**：T2 独立重跑、T4m dyn 量化、T5 可失败测试、自包含材料包、身份/自卫/taint/证据链实现、通信作者联系方式、Related Work/References、完整统计与独立复算。详见 §11.5。

---

## 3. DUMM 形式化（设计原则）

### 3.1 从输入到下一轮唤醒

作为设计原则，v5 第一性流程写成：

```
输入提示词
  → 模态（文本/图/音/视 → 同一词表）
  → 算子①（读）
  → NSML 记忆模态（统一 token 场 ｜ 动态神经元 ｜ 动态突触 = 参数）
  → 算子②（主干）
  → 高置信度输出
  → 输出给用户
  → 反向写回记忆模态
  → 下一轮唤醒
```

形式化地，记第 t 轮输入为 x_t，模态集合为 m∈{text,image,audio,video}；统一分词器 E_m 把各模态映射到共享词表 V 中的 token 序列；位置编码 P 与类型编码 T 也共享。记共享主干为 B，记忆场为 M_t，读算子为 R，写算子为 W，输出头为 H，置信度函数为 c，写回算子为 U，慢循环更新为 Δ。设计上的前向是：

```
z_t = E(x_t, m) ⊕ P ⊕ T
h_t = B(z_t)
r_t, g_t = R(h_t, M_t)          # 算子①：读
M_t' = W(h_t, M_t)              # 写/覆盖/改写
h_t' = h_t ⊕ r_t ⊕ g_t
y_t, c_t = H(h_t')              # 算子②：主干 + 置信度
M_{t+1} = U(M_t', y_t, e_t)      # 反向写回
(Θ_slow)_{t+1} = Δ(Θ_slow, replay)  # 慢循环
state_{t+1} = (M_{t+1}, Θ_slow, ledger)  # 下一轮唤醒
```

这里 `e_t` 是误差/反馈，`Θ_slow` 是慢权重，`ledger` 是写回账本。**这是设计式，不是当前 toy 的全部实现。** 当前实现只在 toy 尺度上实现了其中若干片段，后文会逐项说明缺口。

### 3.2 输入与统一词表

当前 T3a/T4 玩具车的统一词表是 **V=525**，分段为：

| 段 | 词表区间 | 当前 toy 的说明 |
|---|---|---|
| 文本 | 0..255 | UTF-8 字节，128 bytes，超出截断并 pad |
| 基础标签 | 256..260 | 图像/音乐/视频/文本标签与 EOS |
| 图像 | 261..324 | 64 token，2-bit 值 0..3 |
| 音频 | 325..388 | 预留给 T3b；T3b 入场用 64 token，读出 v2/T3c 用 16 token，token 0..7 |
| 视频 | 389..452 | 64 token，2-bit 值 0..3 |
| NSML 记忆 payload | 453..516 | 64 token；当前值域 16 个值，chance 1/16 |
| 记忆角色 | 517..522 | MW/MK/MV/MQ/PAD/ERR；523–524 预留 |

所有段进入**同一个平铺序列**，共享一张 embedding、一个位置系统（连续 `pos=0..L-1` 的 sinusoidal PE，不重置）、一个类型 embedding（16 类）和一个共享主干。当前共享主干是 **d=128、1 层 GRU**；没有按模态分家的 adapter（作为对照的 adapter 只用于旧负结果或控制，不作为候选）。T3a 车 353,437 参数，T2c 改写车 359,597 参数。

### 3.3 算子①：读，以及 NSML 记忆模态

算子①在当前 toy 中被实现为**写头 + 读头 + 门控读出**：

- 第一遍：输入事实块 `[MW,MK,key,MV,value]` 进入共享主干，写头从事实隐状态产生 key/value token；
- 第二遍：把写头产生的 key/value token 放入 NSML 记忆段，事实块本身在 query 时隐藏（fact-hidden），query 必须靠记忆；
- 读头 `FieldTokenReader` 从 query 隐状态读记忆段；同时用 query 与记忆 key 的相似度做门控：`α = softmax(qKᵀ/√d)`，`g = αV`；
- 当前 toy 的最后读出为 `h_q + read + gated + h_q·fast + h_q·slow`，其中 fast/slow 是 128×128 的记忆突触矩阵。

在设计上，NSML 记忆模态由三件事共同构成：**统一 token 场**（payload 与角色 token 同词表）、**动态神经元**（可 grow/prune 的神经元库）、**动态突触 = 参数**（fast/slow，不是外挂表）。当前 T3a 车把统一 token 场与动态突触做了最小实现：场是 64-token payload + 2 槽（T2c 为 4 槽），fast/slow 以 `nn.Parameter` 存在 `state_dict` 中；动态神经元只在 T4h/j/k/l/o/p 的 `dyn` 分支接入。

**重要限制**：当前 toy 的算子①与算子②并没有完全分离成两个独立算子。读头/写头挂在同一个共享 GRU 上，所谓“算子②主干”在当前代码里主要就是这个共享 GRU 与输出头。因此本稿能说的是“读-记忆-主干-输出这条链在 toy 上能跑”，不能说“两个算子已经独立训练并各自可替换”。

### 3.4 动态神经元与动态突触

**动态突触（当前 toy 的实现）**：T3a 车有 fast/slow 两个 128×128 矩阵。fast 是在线、无优化器更新的突触：

```
F_t = 0.95·F_{t-1} + 0.05·Fm/(‖Fm‖_F + 1e-6),   Fm = evᵀ·ek（外积矩阵，128×128）
```

其中 `ev`/`ek` 是记忆 value/key 的 embedding，`Fm` 是外积矩阵，分母是 Frobenius 范数 `‖Fm‖_F`（不是向量范数）；slow 是优化器训练的慢突触。T4c 的 `slow-only replay` 冻结除 slow 外的全部参数，只用回放训练 slow；T4e 对 slow 做幅度 long pruning；T4f/T4g 做剪枝后的慢固化/再生。**这些实验只动 slow 矩阵，不是整个模型的动态权重，也不是完整 ΔW 审计。**

**动态神经元（T4h 起的原型）**：在 353,437 参数 T3a 车上加一个 H0=32 的 dyn 库（`dyn_in/dyn_out`），`grow 2 / prune 1`、无 HMAX。精确阈值如下：

- **T4h / T4l / T4o / T4p 基线**：grow 条件为 query loss > **2.0** 且 `step%10==0`，追加 2 行/列（random×0.02）；prune 条件为 loss < **1.6** 且 `active>16` 且 `step%100==0`，去掉 usage 最低的 1 个（buffer mask，参数不删）；
- **T4k**：同时把 grow 与 prune 两个阈值改为 `GROW_ERR=1.5`、`PRUNE_ERR=0.8`（不是只降 prune），其余同 T4h；
- 训练为 4 阶段 A/B/C/D、每阶段 500 步，**总计 2000 步**（不是每阶段 2000 步），无 slow replay；T4j 为 2000 步 + slow-only 回放 300 步；
- active 数、bank 数、grow/prune 事件都记账，dyn 状态进 `state_dict`。T4h 的 active 为 22/33/30，bank 为 42/52/50，grow 为 10/20/18，prune 为 20/19/20。**路径是通的，但性能没有赢**（见 §6.3）。参数量随 grow 变化，T4h 为 364,189/366,749/366,237，基座 353,437；T4k/l/o/p 同样带着额外参数，存在容量不匹配（§6.4）。

### 3.5 算子②、高置信输出、反向写回与下一轮唤醒

设计上，算子②是记忆模态之后的主干计算，输出头给出 `y_t` 与置信度 `c_t`；只有当 `c_t≥τ` 才直接输出，否则拒答/澄清/查询具。**当前 toy 没有实现这个置信度门**：所有结果都是 argmax 精度，没有校准、没有拒答率、没有“高置信度”阈值。因此本稿中的“高置信输出”只是设计位，不是已验组件。

设计上的“反向写回”是：输出 `y_t` 与误差 `e_t` 经写算子回到记忆模态，下一轮唤醒时 `state_{t+1}` 继续使用。当前 toy 只实现了其中的**局部件**：

- T2a 写回：写头生成 key/value 进场；
- T2e 覆盖：新值覆盖旧值，旧值残留为 0；
- T2c 反馈改写：给错误反馈后改写场；
- T2d 跨会话：`state_dict` 保存 `field_ids` 并重载；
- T4d 慢循环状态重载：slow/fast 与场随 `state_dict` 保存、重载后输出一致；
- **没有实现**：一般性的“输出后自动触发写回”、写回前的置信度门槛、写回后的下一次唤醒闭环、启动时的身份验签、运行中的自卫/证据链。

所以，**“下一轮唤醒”在当前证据中只是状态重载的近似，不是完整唤醒环**。

### 3.6 当前 toy 与设计原则的差距

| 设计项 | 当前 toy 状态 | 审后说明 |
|---|---|---|
| 统一词表/同序列/共享主干 | 有（V=525，1 层 GRU，d=128） | toy 级 |
| 文本+图像+视频+NSML 记忆同场 | T3a 有（2 槽、同源 v12） | 同源；无新源；无 held-out |
| 音频同场 | T3b 有（16/64 token），但只到固定位置 token 读出 | T3b 入场 no_audio=full；T3b v2 只读固定 token；T3c 失败 |
| 算子①读/写/门控 | 有读头、写头、门控读出 | 与算子②共享 GRU |
| 算子②独立主干 | 未分离；与读头共享 GRU | 设计级 |
| 动态突触 | 有 fast/slow；slow-only replay/长剪/重载；只到矩阵层 | 不是完整 ΔW 审计 |
| 动态神经元 | 有 grow/prune 路径；T4h/k/l/o/p 无增益；T4j 组合过但无优势 | 未提供必要性证据；缺容量匹配静态对照 |
| 高置信输出/拒答 | 未做；只有 argmax 精度 | 设计级 |
| 通用反向写回 | 未做；只有写回/覆盖/反馈改写/状态重载 | 设计级 |
| 下一轮完整唤醒 | 未做；只有 `state_dict` 重载 | 设计级 |
| T5 对外接口/副脑协同 | 只做了 Mock 对象边界 smoke；无真实大模型；不是接口契约 | 设计方向未验 |
| 身份验签/签名 manifest | 未做；只有 Ed25519 原型与设计稿 | 设计级 |
| 自卫/证据链/taint 沙箱/工具架/学脏测试 | 未实现/未测 | 设计级 |
| 6.8M DUMM/v5 全链 | 不存在（旧 L1/QA 线的 6.8M 候选不是 DUMM） | 见 §8 第 11 条 |
| 相关工作/文献定位 | 未做 | 本稿已降格为内部技术工作记录 |
| 自包含材料包 | 未建；`材料包/` 为空 | 见 §10/§11.5 |

### 3.7 预注册、种子、统计与评估数据（审后修订）

所有 A 级结果都以“先写预注册、再跑、判据冻结”为纪律，但本稿必须同时写明以下限制：

1. **T2 的“正式性”只在报告层**：三份 formal JSON 仍 `NOT formal`/`passed_prereg=false`/`formal_*_pass_claimed=false`；预注册哈希指向旧文件；与预研 JSON 同 seeds、同准确率（仅耗时不同）；v2 总预注册 mtime 为 18:49:30，而预研结果在 2:45–3:21 落盘，seeds 与预研相同。因此 v2 预注册不构成“对未见数据的预注册检验”，本质是对同一批 toy 数据的重新裁定（§4.1）。
2. **通过/失败结论多由报告裁定**：T3a/T3b/T4b 等 JSON 没有自动 `passed` 字段；结论以报告按预注册判据的裁定为准。T4h/k/o/p 的 JSON `passed=true` 是 smoke 路径；T4l 用 `smoke_passed=true`/`improved=false`；这些字段不能当改善或完整门通过（§11.2）。
3. **“常规每 seed×phase 10 个 eval episode”不成立**：实际评估规模因实验而异——T2a 50 episodes×8 queries/seed（400 queries/seed）；T2b-2 400 gate decisions/seed、150 need queries/seed；T2c-2 50 episodes、800 queries/seed、100 initial-wrong/seed；T2d/T2e 20 episodes/seed（T2d 160 queries/seed）；T3a 10 episodes/phase/seed；T3b v2 8 张平衡卡/phase/seed；T3c-v2 8 条/模态/phase/seed（2/类）；T4 20 episodes/phase/seed；T5a 1 条/seed、T5b 2 条/seed。逐项见 §10.3。
4. **评估数据也在 TRAIN 池**：T3a/T3b/T3c 的评估卡均取自 v12 TRAIN 池（T3a 用索引 1000+i、T3c 用 3000+i、T3b v2 用 TRAIN 池内 8 张平衡卡），没有 held-out/dev/test。T3b/T3c 的音频/视频卡经 `split=='train'` 过滤/`load_video_cards()`。因此“同源”不只是“不是 source-disjoint 新源”，还意味着**评估没有数据留出**；fresh seeds 是模型种子，不是数据留出，不能读成“泛化”。
5. **统计**：全篇 3 seeds；没有完整 95% CI、没有功效分析、没有多重比较控制、没有 ≥5 seeds、没有独立第三方复算。本稿 §11.3 对部分比例补了原始计数与 Wilson 粗略区间，但这是**描述性精度提示**，不是论文级推断；同一模型/任务内的样本不独立。
6. **探索性 vs 确认性**：T3b-v2、T3c-v2、T4c、T4k/T4l/T4o/T4p 都带有失败后改题/重开/顺序试错的性质；每条有自己的预注册（时序上先于本轮运行），但整个研究序列是自适应的，没有家族错误率控制；不能把“多次都没达到”当作多次独立确认，也不能据此排除某个机制。
7. **样本量/效应量**：部分 eval 规模只有 8–10 条/phase/seed，比例粒度过粗；T4h/T4k 等小效应（+.05）在 60 条/phase 的规模下不能与噪声区分。以 T4h A 为例（每 seed .20/.50/.05，均值 .25；60 条/phase），对照 T4c no-dyn A（.25/.55/.00，均值 .2667；60 条/phase），均值差约 .0167，约等于 1 条/60；按二项近似 SE≈.08，+.10 仅约 1.3 SE，95% CI 半宽约 ±.15。因此“未达 +.10”只能说明未达预设改善线，不能判“无效应/必要性为负”。

---

## 4. T2：合成 toy 预研子门（报告层重新裁定，非正式独立重跑）

### 4.1 五子门：不同车、合成任务、报告层裁定

本稿对 T2 的准确表述是：**在 `t2_v5_formal_results.md` 这一报告文件中，作者按 `t2_v5_formal_pre_registration_v2.md` 判据把五个合成 toy 子门重新裁定为通过；这不是 JSON 机器可读的 formal 通过，也不是独立新数据/新 seeds 的重跑。** 本稿选择审稿人甲 M1 的路线 (a)：降级标签，不使用“正式五子门通过”作为 A 级标题，并保留原 JSON 的 `NOT formal` 记录。

| 子门 | 车参数 | 前证（预研报告） | 报告层裁定 | 关键读数（3 seeds） |
|---|---:|---|---|---|
| T2a 写回 | 340,106 | `t2a_full_results.md`（前证） | `t2_v5_formal_results.md`（报告层） | model_write **1.000**；script_write 1.000；no_write .0425；random .0525；corrupt .0000；zero .0583；memoff .0425；写头 key/value 1.0 |
| T2b-2 写/不写 | 356,684 | `t2b2_results.md`（前证） | `t2_v5_formal_results.md`（报告层） | gate_acc **.9925**；need recall **.9822**；no_write miswrite **.0013**；need_readback **.9711**；always_write gate .375；always_skip .625；random .4933 |
| T2c-2 反馈改写 | 407,183 | `t2c2_full_results.md`（前证） | `t2_v5_formal_results.md`（报告层） | model_rewrite fix **1.000**；no_rewrite .000；random .0633；without_feedback **.060**；feedback_only 1.000；初始读回 .875；反馈差 .940 |
| T2d 跨会话 | 340,106 | `t2d_t2e_formal_results.md` | 报告层（T2d 只支持主指标） | cross-session **1.000**；`state_dict` 含 `field_ids`；重载后场与参数一致 |
| T2e 覆盖 | 340,106 | `t2d_t2e_formal_results.md` | 报告层（T2e 只支持主指标） | 答新值 **1.000**；旧值残留 **.000** |

**底层 JSON 与预注册元数据（审稿人甲 M1、乙 M1 核验；本稿未改旧文件）**：

1. `t2a_formal_results.json`：`status=full_prereg_run`，但 `gate="T2a-pre-study-synth (T2A-SynthKV1); NOT formal T2a gate"`，`passed_prereg=false`，`formal_t2a_pass_claimed=false`；`note` 自述“synthetic pre-study ... NOT a formal T2a gate pass”。`prereg_file=t2a_pre_registration.md`，`prereg_sha256=8d0d3d2f…`（与磁盘旧文件相同）。
2. `t2b2_formal_results.json`：`gate="T2b-pre-study-synth (T2B-SynthKV2); NOT formal T2b gate"`，`passed_prereg=false`，`formal_t2b_pass_claimed=false`；`prereg_file=t2b_pre_registration.md`，`prereg_sha256=aa4a1364…`。
3. `t2c2_formal_results.json`：`gate="T2c-2-pre-study-synth (T2C-SynthKV4); NOT formal T2c gate"`，`passed_prereg=false`，`formal_t2c_pass_claimed=false`；`prereg_file=t2c2_pre_registration.md`，`prereg_sha256=5f2b2b8b…`。
4. 上述三份 JSON 均未引用 `t2_v5_formal_pre_registration_v2.md`（其 sha 为 `9557d4cd…`）；v2 预注册 L3 也写“T2d/T2e 已跑”。**v2 判据是在同批预研结果已知之后写的**；时间上，v2 预注册 mtime 18:49:30，预研 JSON 2:45–3:21，formal JSON 18:50–18:54；seeds 与预研完全相同。
5. **formal 与预研 JSON 的所有准确率字段相同，只有耗时字段不同**：T2a 仅 `train_s`×3 与 `elapsed_s` 不同（如 16.87→13.85 等）；T2b-2 仅 `train_s`×3 与 `elapsed_s`；T2c-2 仅 `train_s`/`stage1_s`/`stage2_s`×3 与 `elapsed_s`。即：同 seeds、同代码的确定性重执行，**不是独立新数据/独立复现**。
6. `t2d_cross_session_formal_results.json`：`note` 仍写“smoke; 3 seeds; 200 steps; NOT formal T2”，而字段 `steps=1000`；无 `prereg_file`/`prereg_sha256`；只有 `cross_session_acc` 与训练期 arms，**预注册任务描述中的“不保存/空场/script_write”对照未出现**。
7. `t2e_overwrite_formal_results.json`：`note` 仍写“300 steps; NOT formal T2”，字段 `steps=1000`；无 `prereg_file`/`prereg_sha256`；只有 `overwrite_new_acc`/`old_value_still_acc`/`train_accuracy`，**预注册任务描述中的“不覆盖/写错槽/corrupt value”对照未出现**。

**本稿的 T2 表述与边界**：

- 本稿把 T2 称作“**合成 toy 预研五子门（报告层重新裁定）**”，不再称“正式五子门通过”；`T2_formal_passed=true` 只出现在 `t2_v5_formal_results.md` 报告层，**不是本文 A 级 formal 证据，也不是 JSON 自动通过**。
- 本稿不把 T2 五子门写成统一车/一次全链：T2a/T2b-2/T2c-2 是不同车（340,106/356,684/407,183），T2d/T2e 是同车 T2A（340,106）的扩展；**T2 完整“统一车”尚未建**。
- 本稿不把 T2d/T2e 写成“对照齐全”或“预注册全过”：它们只支持主指标，预注册任务描述中的对照未跑；这是未解决项（§11.5）。
- 路线 (b)（新预注册、未见数据/新 seeds 的独立重跑与 JSON 元数据对齐）**未做**；本稿保留旧 JSON 原样，不静默改数值/记录（审稿人甲 M1 必改第 5 条）。

**读数意义（逐条限定）**：

- T2a 说明“写头自己生成 token 进场、只给 query key 能读回”的闭环在合成任务上能到 1.0；它不是正式 T2a 的“跨任务泛化”，也不是独立重跑。
- T2b-2 说明“该不该写”的门控在这个合成任务上能到 .9925 左右；它不是真实教材里的自主判断。
- T2c-2 的关键是 **swap-fault**：把两个槽的 value 互换，场里没有重复/缺失，单看错误位置推不出答案；只有给 `ERR` 反馈与错误位置 mask 才能修。`without_feedback=.060` 与 `model_rewrite=1.000` 的差距，支持“改写依赖反馈”这个结论。它仍不是正式的、跨任务的 T2c。
- T2d 说明 `field_ids` 能进 `state_dict`，新建模型后重载只给 key 仍能读回 1.0；这是“跨会话”的 toy 近似，不是长期记忆；对照未跑。
- T2e 说明覆盖能消掉旧值；它只改场，不等于“改写知识”；对照未跑。
- **限制**：五子门参数在 0.2–0.4M 量级（T2a/T2d/T2e 340,106；T2b-2 356,684；T2c-2 407,183），不是 6.8M；不是完整 DUMM；不是统一的一辆车；不是独立新数据重跑。

### 4.2 T3a 车上的 4 槽 T2c 集成：359,597 参数

在 T3a 353,437 车的 fact-hidden 场上，另有一台 `T3ARewriteCar`，参数 **359,597**，做 4 槽的 T2c 简化集成。它和 T2c-2 不是同一个任务：4 槽、swap-fault (0,1)(2,3)、反馈给 query key + wrong token + partner 槽但不含正确 value，rewrite 后写 memory 再 query。

| 指标 | A | B | C |
|---|---:|---:|---:|
| query_after（model rewrite） | **.9667** | **.8667** | **.8667** |
| rewrite_correct | 1.0 | 1.0 | 1.0 |
| no_rewrite | .2333 | .1000 | .1000 |
| without_feedback | .1667 | .1667 | .0667 |
| script（强制真值 memory） | .9667 | .8667 | .8667 |

- 3 seeds（20261251–53；T2a seeds 20261225–27）×1500；A/B/C 是同一 T3a 任务的 **eval 抽样组**，不是 3 个 seeds、不是任务阶段；chance（4 值）=.25；no_rewrite 均值 .1444，低于 chance；model 均值 .9000；script 与 model 相等，因为 rewrite 头已经 3 seed 全 1.0。
- **2 槽版不算的原因**：2 槽 swap 后改写一槽会让两槽都成真值，`no_rewrite` 也可到 .5，无法看出改写因果；4 槽把“两槽都真”打散，才有因果可测。
- **仍然不是正式 T2c/T3a**：无预注册，key/value 头在 T3a 场上做真值监督（T2a 写头不能冻结迁移）；只有 4 槽 toy。它是“T2c 集成探索”，不是正式 T2c 通过。

### 4.3 T2 的失败与诊断（留档）

- 2 槽诊断曾出现“before 1.0、after 0.0、rewrite 1.0”；定位是 `true_val` 取错（把预测值当作真值）导致场被写错。改成诊断用 `use_gt=True` 后，h3 路径能通；但 `use_gt=True` 是诊断，不是正式证据。
- 冻结 T2a 写头迁到 T3a 失败：`key_acc 0.0 / value_acc 0.5`。说明 T2a 的 340k 车与 T3a 的 353k 车场/位置/头不对齐，**不能靠冻结迁移**；T3a 内要单独监督 key/value 头。
- 这些诊断保留在 `t3a_v5_rewrite_diag_results.md`。它们没有把“rewrite 1.0”冒充成“query 读回 1.0”，也没有把 2 槽结果冒充成正式 T2c。

**T2 小结**：合成 toy 预研五子门在报告层被重新裁定为通过，但正式性只在报告层，底层 JSON 仍 NOT formal，且不是独立重跑；T2c 4 槽集成在 T3a 车上给出 359,597 参数的探索性读数；T2 不是一辆统一车，T2c 集成不是正式 T2c，T2 完整仍未完成。

---

## 5. T3：同源 toy 模态与记忆

### 5.1 T3a：记忆因果 fresh-seed 报告层复跑

**车与数据**：`T3AFactHiddenCar`，353,437 参数，V=525，d=128，1 层 GRU；2 槽；文本 128 bytes、图像 64 tokens、视频 64 tokens、NSML memory 64 token payload/16 值；**T3a formal 不含音频**；v12 TRAIN only，**同源**，不是 source-disjoint 新源；fresh seeds 20261261–63，T2a 写头 seeds 20261271–73；3 seeds×1500；**每 seed×phase 10 个 eval episode（3 seeds 合计 30/phase）**；写头用 T2a 初始化后在 T3a 场内用 `key_loss+value_loss` 监督，无脚本写 memory；query 时事实块隐藏。

**A/B/C 的定义（审稿人甲 M5 必改）**：`build_video_episode()` 中 phase 只进入 RNG 种子（`seed*1000003 + idx*97 + {"A":1,"B":2,"C":3}[phase]`）；因此 **A/B/C 是同一 fact-hidden 任务的 3 组 eval 抽样，不是 3 个任务阶段，也不是 3 个 seeds**。3 seeds 是 20261261/62/63；每 seed 每 phase 10 条。表列 A/B/C 是“抽样组”的 3 seeds 均值。评估卡取自 v12 TRAIN 池（索引 1000+i），**没有 held-out/dev/test**；fresh seeds 是模型种子，不是数据留出。

| 指标 | A | B | C |
|---|---:|---:|---:|
| full | **.8667** | **.9333** | **.9333** |
| no_memory | .0333 | .0667 | .0667 |
| corrupt | .0333 | .1667 | .0333 |
| no_type | .6000 | .5333 | .5667 |
| write key/value | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 |

**逐 seed 原始值（从 JSON 抽取）**：

| seed | full A/B/C | no_memory A/B/C | corrupt A/B/C |
|---|---|---|---|
| 20261261 | .9/1.0/.9 | .1/.1/.0 | .0/.0/.1 |
| 20261262 | .9/.9/1.0 | .0/.1/.0 | .1/.1/.0 |
| 20261263 | .8/.9/.9 | .0/.0/.2 | .0/.4/.0 |

- 逐 seed×phase full 最低 **.80**；按 30 条/phase 计，full A 26/30、B 28/30、C 28/30；Wilson 粗略 95% 区间分别为 [.703,.947]、[.787,.982]、[.787,.982]（同一模型/任务内样本不独立，仅作精度提示）。no_memory A/B/C 为 1/30、2/30、2/30；corrupt A/B/C 为 1/30、5/30、1/30。
- 预注册判据：3 seeds 齐、每 seed×phase full≥.70、full 均值≥.80、no_memory 均值≤.20、full−no_memory≥.50、corrupt 均值≤.20、full−corrupt≥.50、写头精度记录。全部满足；**报告层裁定** `T3a_formal_memory_passed=true`（fresh-seed，同源 toy 层）；JSON 无 `passed` 字段。`no_type` 只报告，不作为硬条件；它低于 full，说明类型信息看似有作用，但不等于“类型理解”。

**能说**：在同源 v12 的 toy 任务上，fresh model seeds 复现了“记忆被写入、被 query 读回、被 corrupt 会掉”的因果。**不能说**：T3a 是完整 T3；没有音频、没有新源、没有 held-out、没有 6.8M；只到 2 槽/64 token；没有证明“认知水平/融会贯通”，也没有证明“原生全模态已验”；fresh-seed 不是数据留出，不是“泛化”。

### 5.2 T3b 音频：入场 smoke、读出 v1 失败、v2 通过（固定 token）

**T3b-audio 入场 smoke**：同一 353,437 车，把音频（music/audio 卡）作为 `TAG_MUSIC + AUDIO_LO+token` 段接入同一 V=525 场；音频 64 token，token 0..7，`T_AUDIO_RESERVED`；与文本/图像/视频/记忆同序列。seeds 20261281–83，T2a seeds 20261291–93，3 seeds×1500。结果：full .9667/1.000/.9667；no_memory .1333/.0667/.0667；corrupt .0667/.1333/.0333；**no_audio 与 full 完全相同（.9667/1.000/.9667）**；写头 1.0。按预注册 smoke 判据通过（报告层）；报告明确写：**音频只是入场，不参与任务，不能证明音频被使用，更不能证明音频理解**。注意：被引文件名为 `t3a_v5_audio_formal_results.md`，但正文/预注册性质是 **smoke**，不是正式音频任务（§10.2）。

**T3b-audio 读出 v1（失败）**：64-token 音频放在视频前，目标是音频 pos5 token；8 类目标（token 0..7，chance .125）；seeds 20261301–03，T2a seeds 20261311–13；3 seeds×1500。full .4000/.4333/.4000，no_audio 完全相同（.4000/.4333/.4000）；逐 seed full/no_audio 为 .5/.4/.5、.4/.5/.4、.3/.4/.3（每 seed 的 no_audio 与 full 相同）；写头 .9833–1.0。预注册要求 full≥.80、no_audio≤.25，均不过；`T3b_audio_read_smoke_passed=false`。诊断线索：目标分布不均衡（token 5 占多数，majority 约 .4）、目标离 query 太远（1 层 GRU 未读出）。v1 保留，不改判（`t3a_v5_audio_read_results.md`）。

**T3b-audio 读出 v2（报告层通过；失败后改题重开）**：修正为 16-token 音频、移到 facts/memory 之后、query 之前；目标从 8 类缩成 4 类（token 3/4/5/6，chance .25）；eval 用 8 张平衡卡（target 3/4/5/6 各 2 张）；fresh seeds 20261331–33，T2a seeds 20261341–43；3 seeds×1500。full .8750/.8333/.8333；no_audio .2083/.2917/.2917；写头 1.0。逐 seed full：20261331 .875/.875/.875；20261332 .875/.875/.875；20261333 .875/.75/.75；no_audio：20261331 .25/.25/.25；20261332 .25/.25/.375；20261333 .125/.375/.25。按 24 条/phase 计，full A/B/C 为 21/24、20/24、20/24；no_audio 为 5/24、7/24、7/24；Wilson 粗略区间 full A [.690,.957]、B/C [.641,.933]；no_audio A [.092,.405]、B/C [.149,.492]。预注册硬判据全过；报告层 `T3b_audio_read_v2_passed=true`（JSON 无 `passed` 字段；toy smoke，同源，16-token 音频 token 读出）。

**审稿人 m2 要求的可比性说明**：v1→v2 不只“缩短/移近/平衡卡”——目标类别从 8 类（chance .125）缩成 4 类 3/4/5/6（chance .25），音频 64→16 token，位置从视频前移到 facts/memory 之后，eval 换 8 张平衡卡。**v1 与 v2 的准确率不可直接比较**（chance、任务难度、卡片数都变了）；v2 是失败后的探索性重开，不是对 v1 的追认或修复性通过。**仍不是音频理解/语义**：读的是音频段一个固定位置的 4 类 token，不是听辨、语音或音乐语义；音频只有 16 token；同源无新源；T3b v2 的 8 张卡也在 TRAIN 池内。

### 5.3 T3c 全模态读出：v1 设计泄漏，v2 失败

**T3c-v1（设计泄漏）**：同一 353,437 车，四段（文本 128、图像 64、视频 64、音频 16）都在；把每段 POS=5 的 token 设成类别 0..3；query cue 指明读哪一段；输出类别 0..3。seeds 20261431–33，T2a seeds 20261441–43，3 seeds×1500。结果 full 与 no_cue 几乎相同（full 各模态均值约 .833–.917；no_cue 约 .875–.917），`passed=false`。原因不是“模型不会多模态”，而是**四段 POS=5 都设成同一个 class c**，no_cue 也能从任意段读出 c，cue 没有因果。v1 保留，不覆盖（`t3c_allmodal_read_results.md`）。

**T3c-v2（修正后仍失败）**：只把 query cue 指明的模态 POS=5 设成 class c，其余三段 POS=5 设成不等于 c 的随机 class；无 cue 时把 query 的 cue 位置置 PAD。fresh seeds 20261451–53，T2a seeds 20261461–63；3 seeds×1500；四模态 eval 各 8 条/phase（2/类，chance .25）。结果按 `t3c_allmodal_read_v2_results.json`，**四模态均值** full 约 .1667/.2083/.2500（A/B/C），no_cue 约 .2083/.2917/.2500；chance=.25；写头 key/value ≥ .9375/1.0；`passed=false`。

**每模态读数（审稿人甲 M4 必改；从 JSON `runs[i].full[phase][modality]` 抽取；JSON 的 0/1/2/3 对应 text/image/video/audio）**：

| phase | full text | full image | full video | full audio | full 四模态均值 | no_cue（四模态相同） |
|---|---:|---:|---:|---:|---:|---:|
| A | .2083 | .2083 | .1250 | .1250 | .1667 | .2083 |
| B | .2500 | .1667 | .1250 | .2917 | .2083 | .2917 |
| C | .2083 | .2917 | .2083 | .2917 | .2500 | .2500 |

- 按 96 条/phase（3 seeds×4 模态×8 条）计，full 四模态合并比例 A/B/C 为 16/96、20/96、24/96；Wilson 粗略 95% 区间约 [.105,.254]、[.139,.300]、[.174,.347]（审稿人甲复算；区间触及/包含 .25）。**full 仍在 chance 附近（约 .167/.208/.250），没有达到 full≥.70；no_cue 低于 ≤.40 的对照线（约 .208/.292/.250），但 full 的硬判据未达，T3c 仍未过。**
- **不能写“模型没有学会按 cue 选模态”作为一般性结论**：准确表述是“在本任务、本样本量（8 条/模态/phase）、3 seeds 下未达预注册判据；不能排除训练/任务难度/样本量因素”。`T3c-v2` 是修泄漏后的探索性重开，不是 v1 的追认；不使用“证明不会多模态”的措辞。
- **缺件**：`t3c_allmodal_read_v2_results.md` 在实际目录中不存在；目前只有 JSON、预注册与代码（`t3c_allmodal_read_v2.py`）。本稿不伪造 md，不覆盖 v1；§10/§11 记录缺件。JSON 中 `mean_full`/`mean_no_cue` 的 0..3 键按代码是模态 0..3（text/image/video/audio），不是类别 0..3；每模态读数来自 `runs[i].full[phase]` 的 4 个模态键。

### 5.4 T3 的边界、评估来源与统计

- **T3a 只到** text+image+video+memory 的同源 toy；**T3b 入场**只到“音频能共存、不破坏记忆因果”（no_audio=full）；**T3b 读出 v2** 只到固定位置 4 类 token；**T3c** v1 设计泄漏、v2 失败。
- **没有 source-disjoint 新文本/图像源，没有新源音频/视频，没有 held-out/dev/test，没有 6.8M，没有四模态全对照的 T3 通过**。T3a/T3b/T3c 都是台架，不是整车。
- **A/B/C 的统一说明**：在 T3a/T3b/T3c 中，A/B/C 是同一任务的 3 组 eval 抽样；在 T4 中，A/B/C/D 是 4 个任务阶段；两者不要混读（§10.3）。
- **探索性**：T3b-v2 与 T3c-v2 都是失败后改题重开；整个 T3 序列没有多重比较控制；不能拿“v2 通过/失败”当作独立确认或排除。
- **统计**：3 seeds；原始预注册未要求完整 CI；本稿只对部分比例补了原始计数与 Wilson 粗略区间；没有功效分析；T3b-v2 只有 8 张卡/phase/seed，比例粒度过粗；T3c 8 条/模态/phase/seed，CI 宽；这些限制不能靠“均值过/不过”消除。

---

## 6. T4：慢循环、长剪、状态重载与动态神经元

### 6.1 慢循环正向部分：T4a/T4b/T4c/T4d

**T4a 回放保留（报告层过）**：353,437 车；32-key 固定映射；阶段 A（key 0..7）→B（key 16..23）；每 episode 2 个 facts（不含 query key）+ memory；query 的 value 不在 facts/memory 里，必须靠权重映射。A 750 步→B 750 步；full 在 B 阶段每 4 步回放 1 个 A episode；no_replay 不回放。seeds 20261361–63；3 seeds。full A/B 1.000/1.000；no_replay A .3333（逐 seed .45/.25/.30），B 1.000。判据过，但只是“回放保留”，**不含 slow-only ΔW、grow-prune、长剪、结构长剪**（`t4_replay_continual_results.md`）。

**T4b 慢循环固化（未过）**：A→B 无回放后，冻结除 slow 外全部参数，只用 A/B 回放 300 步。seeds 20261371–73。no_replay A **.7667**（逐 seed .5/.9/.9；46/60），B 1.0；slow_cons A/B 1.0/1.0；base hash 不变，slow hash 变。slow-only replay 确实改了 slow、也把 A 从 .7667 拉到 1.0，但 **no_replay A 没有掉到预注册要求的 ≤.50**，对照不成立，按杀条件 `T4b_slow_consolidation_passed=false`。不换 seed、不改阈值、不追认、不重跑（`t4b_slow_consolidation_results.md`）。这是**失败留档**，不能写成“慢固化救援被证明”。

**T4c 四阶段慢固化（报告层过；T4b 失败后的探索性重开）**：A→B→C→D 各 500 步、无回放；3 seeds 20261401–03；no_replay A/B .2667/.2667，C .8，D 1.0；逐 seed no_replay A 为 .25/.55/.00，B 为 .10/.45/.25，C 为 .70/1.0/.70，D 全 1.0；冻结 base/GRU/head/reader，只训 slow 回放 300 步后 A/B/C/D = .95/1/1/1（逐 seed slow_cons A .9/1/.95，B/C/D 全 1）；base hash 不变、slow hash 变。判据过；`T4c_slow_consolidation_passed=true`（报告层；toy，slow-only replay ΔW）。

**审稿人 m2 要求的可比性说明**：T4c 是在 T4b 对照不成立（no_replay A 未降到 .50 以下）之后，从 **2 阶段（A→B）换成 4 阶段（A→B→C→D）** 的更易遗忘任务；它不构成对 T4b 的追认，T4b 与 T4c 的任务/阶段数不同，准确率不可直接比较。T4c 仍**不是完整 T4**：没有 grow-prune/长剪/动态神经元/ΔW 审计（`t4c_slow_consolidation_4phase_results.md`）。

**T4d 状态重载（报告层过）**：T4c 后保存 `state_dict`，新建 `T3AFactHiddenCar` 重载；3 seeds 的 reload A/B/C/D 与重载前逐项一致（reload A .9/1/.95，B/C/D 全 1）；base hash、slow hash 相同；`fast/slow` 在 `state_dict`。修复记录：`mem_field` 是变长 buffer，重载前需按原 shape 分配，否则 size mismatch。判据过（`t4d_state_reload_results.md`）。**这是状态重载，不是“下一轮完整唤醒”**：没有启动验签、没有在线写回闭环。

### 6.2 长剪与恢复：T4e/T4f/T4g/T4i

- **T4e 90% 慢突触长剪（报告层过，但逐 seed 有边界）**：T4d 3 个 checkpoint，只对 slow 做幅度 top-k 剪枝，不重训、不回填。90% 时 A/B/C/D 均值 .7833/.8500/.9833/1.0000；逐 seed A 为 .70/1.00/.65（47/60），seed3 低于 .70；90% B 逐 seed .80/.95/.80，C .95/1/1，D 全 1。95% 时 A/B 掉到 .65/.6333（逐 seed A .55/.95/.45；B .45/.75/.70），99% 时 A/B/C 掉到 .2833/.2333/.5667；说明 90% 已近边界。**90% 只有均值判据通过**；不能写成“每个 seed 都稳过”或“95% 也行”（`t4e_long_pruning_results.md`）。
- **T4f 90% 长剪后慢固化（报告层过）**：剪后冻结除 slow 外，回放 100 步；A .7833→.9667；逐 seed recovered A 1.0/1.0/.90（58/60）；B/C/D recovered 1.0/.9833/.9833；base 不变、slow 变。判据过（`t4f_prune_retrain_results.md`）。
- **T4g 90% 长剪后慢突触再生（报告层过）**：剪后从**被剪成 0 的约 14,745 个 slow 元素（90%×16,384）中随机再生 5%（约 737 个）**，不是占整个 128×128=16,384 slow 矩阵的 5%；再生值 `N(0,0.02)`；再用 slow-only 回放 100 步。`pruned_regrow` 均值 A/B/C/D = .7833/.8667/.9833/1.0；`recovered` 均值 A/B/C/D = .9667/1.0/1.0/.9833；逐 seed recovered A 1.0/1.0/.90；grow_count 每个 seed 737。base 不变、slow 变。判据过（`t4g_prune_regrow_results.md`）。**这是 slow 突触元素的 grow/prune toy，不是动态神经元的 grow/prune**。
- **T4i 慢/快消融（报告层过；仅这组 checkpoint 的推理期）**：T4d checkpoint 推理期把 slow/fast 置零；3 seeds；full A/B/C/D .95/1/1/1；slow0 .15/.1333/.3833/.95（逐 seed A .05/.40/.00，B .00/.25/.15，C .25/.65/.25，D .95/.95/.95）；fast0 与 full 逐 seed 完全相同；both0 与 slow0 相同；base 不变。该组 checkpoint 的保留主要落在 slow，fast 在推理期没有可见贡献。**不能据此说 fast 在所有任务/训练期都没用**；这里只说明这组 checkpoint 的推理期（`t4i_slow_fast_ablation_results.md`）。

### 6.3 动态神经元：路径通，但无性能增益

T4h 在 353,437 车加 H0=32 的 dyn 库，grow 2/prune 1，无 HMAX；4 阶段 A/B/C/D **每阶段 500 步、总计 2000 步**（审稿人甲 M5：原稿误写为“各 2000 步”）、无 slow replay；3 seeds 20261401–03。active 22/33/30，bank 42/52/50，grow 10/20/18，prune 20/19/20，dyn 状态全在，`any_grow_or_prune=true`；参数 364,189/366,749/366,237（基座 353,437）。**路径 smoke 过，但性能没有赢**：A/B/C/D .2500/.1667/.6500/1.0000；逐 seed A .20/.50/.05，B .00/.40/.10，C .35/.95/.65，D 1/1/1；对照 T4c 无 dyn/no-replay 同 seeds 为 .2667/.2667/.80/1.0（逐 seed A .25/.55/.00，B .10/.45/.25，C .70/1.0/.70）。**T4h 的预注册没有 +.10 改善线**，只要求 3 seeds、state 有 dyn、至少一次 grow/prune、性能照实记；因此准确说法是：**T4h 路径 smoke 过、无性能增益、照实记为负；JSON `passed=true` 是 smoke 路径，不是改善通过**（审稿人甲 m1、乙 M8/m3）。

后续针对“为什么没赢”的消融（T4k/T4l/T4o/T4p）全部有 +.10 预注册改善线，且**均未达到**；它们不是“多次独立确认”，而是 T4h 后的顺序探索性变体（§3.7/§6.4）：

| 变体 | 配置/阈值 | A | B | C | D | 判定 |
|---|---|---:|---:|---:|---:|---|
| T4h（dyn，ReLU） | GROW_ERR 2.0 / PRUNE_ERR 1.6 | .2500 | .1667 | .6500 | 1.0000 | 路径通，无增益；预注册无 +.10 线 |
| T4k（阈值复测） | GROW_ERR 1.5 / PRUNE_ERR 0.8（两个都改） | .2500 | .2167 | .6500 | 1.0000 | B +.05，未达 +.10；JSON passed=smoke |
| T4l（read-specific dyn） | GROW_ERR 2.0 / PRUNE_ERR 1.6；dyn 加在 query last | .3000 | .2167 | .7667 | 1.0000 | A +.05、B +.05；C +.1167 为探索性观察（C 不在判据）；`improved=false` |
| T4o（tanh） | GROW_ERR 2.0 / PRUNE_ERR 1.6；激活 ReLU→tanh | .2500 | .2000 | .5833 | 1.0000 | B +.033、C −.067；未达 +.10 |
| T4p（linear） | GROW_ERR 2.0 / PRUNE_ERR 1.6；激活 ReLU→linear | .3000 | .1667 | .6000 | 1.0000 | A +.05、C −.05；未达 +.10 |

- T4l 的 C 比 T4h 高 .1167，这只是探索性观察；T4l 预注册改善判据只认 A 或 B 的 +.10，因此仍 `improved=false`，不写成“部分有效”。T4o/T4p 报告分别写 `T4o_dyn_tanh_passed=false`、`T4p_dyn_linear_passed=false`；T4h/T4k/T4o/T4p 的 JSON `passed=true` 是 smoke 路径，不是改善通过；T4l 用 `smoke_passed=true`/`improved=false`（§11.2）。
- **T4j 动态神经元 + 慢循环（组合报告层过，但动态神经元仍无增益）**：T4h 的 dyn 车在 4 阶段 500×4=2000 步后冻结除 slow 外全部参数（base/GRU/head/reader/dyn 冻结），A/B/C/D 回放 300 步；dyn_no_slow A/B/C/D .25/.1667/.65/1.0（逐 seed 同 T4h）；dyn_slow 1/.95/1/1（逐 seed A 1/1/1，B .85/1/1，C 1/1/1，D 全 1）；slow 变。组合 smoke 过，但 **T4c 无 dyn 的 slow-only 已是 .95/1/1/1**，T4j 的 B 还略低（.95 对 1.0）；没有证据说动态神经元提升。**T4 的动态神经元当前只得到“路径通、无增益”，不是“必要性为负”**。

**T4m 256 级量化（报告层过；只到 slow/fast 的受限零下降）**：T4d 3 个 checkpoint（20261401–03，无 dyn 库），推理期把 `slow/fast` 按张量 min/max 量化到 256 个等间隔电平再反量化；变体只有 `slow256`/`fast256`/`both256`，**没有 `dyn_in/dyn_out`，也没有在 dyn 车（T4h 型）上做任何量化**。每 phase 20 eval/seed。结果：full/slow256/fast256/both256 在 A/B/C/D 全部为 .95/1/1/1；slow256 相对 full 下降为 0/0/0/0；量化误差 slow 约 1.17e-3–1.33e-3，fast 约 4.75e-5–4.95e-5；base 不变。**T4d 的 full 已经在 .95/1/1/1，A/B 无 headroom**；`quantized_all` 的机器判据只检查 `slow256`/`both256` 的 slow max_err，**没有检查 `fast256` 的 max_err**（审稿人乙 m4）。因此准确表述只能是：**“在 3 个 T4d checkpoint 上，推理期对 slow/fast 做 per-tensor 256 级量化，未观察到 A/B/C/D 下降（受天花板限制）；该设置下的量化不是这 3 个 checkpoint 读数下降的原因。”** **不能写“256 级量化不是动态神经元无增益的原因”——T4m 未量化 dyn 权重、未在 dyn 车上检验、也未检验非饱和阶段/训练期量化。** `t4m_quant256_pre_registration.md` 本身写了越界推断（“若不掉，256 级量化不是当前动态神经元无增益的原因”）；本稿指出该预注册推断有偏，结论以降级后的为准，旧预注册/旧报告不静默改（审稿人乙 m15）。若作者要保留因果排除，必须补做 dyn 车上的 `dyn_in/dyn_out` 量化（推理期与训练期）与逐 seed/CI；**未做**。

**补充负结果（T3a 车上的 dyn bank，旁证，不是正式 T4）**：`t3a_v5_video_fastslow_dyn_car_results.md` 中，353,437 基座＋dyn bank 共 361,629 参数、3 seeds×1500、v12 同源 toy；无 dyn 的 A/B/C = .9667/.9000/.9000，加 dyn bank 后 = .9333/.8000/.8667（B −.10、C −.033、A −.033）；报告明确写“dyn bank 在这台车上掉分，是负结果”。这是动态神经元在 T4 之前另一台 toy 车上的失败旁证，不能当正式 T4，但支持“当前任务下无增益”的限定判断。

**用户 2026-12-24 机制解释（待验证，不改现有裁定）**：用户指出动态神经元失败是因为**硬机制遗忘**：grow/prune 是硬剪/硬删，被剪掉的单元/连接是物理移除；已学权重/路径随之丢失，不能算功能性遗忘（衰减/门控/降权/休眠才是可恢复的）。当前 T4h/k/l/o/p 的“路径通、无性能增益”应首先怀疑硬剪机制，而不是先归因于任务不需要动态神经元；修法应是软门控/软掩码/不删结构、剪前回放、`state_dict` 快照与可恢复，把硬删改成降权/休眠。以上是待做/待验证的机制解释，未补实验，不改变 T4 负结果。

**T4s 软门控探索性对照（`t4s_soft_dyn_neuron.py`，seed 20261401–3；seed 1 预注册，seeds 2–3 后补；非完整 T4）**：把 T4h 的硬 prune（`dyn_active=False`）改为软门控（不删结构，`dyn_gate[take] *= 0.25`）：
- 三个 seed 均值：软门控 A .250 / B **.283** / C **.700** / D 1.000；T4h 硬剪 A .250 / B .167 / C .650 / D 1.000；均值 **.558 vs .517**；
- 三 seed 逐 seed：软门控 A .15/.50/.10、B .20/.40/.25、C .55/.95/.60、D 1/1/1；硬剪 A .20/.50/.05、B .00/.40/.10、C .35/.95/.65、D 1/1/1；
- 软门控 gate mean .918/.938/.913；bank 42/52/50；grow 10/20/18；参数 364,189/366,749/366,237；state 含 `dyn_gate`；
- 存活子集复核（seed 1–3，gate≥0.5/0.9/0.99 为同一集合）：alive_units 38/42、48/52、45/50；三 seed 的 A/B/C/D 与全量**完全一致**（.15/.20/.55/1.00；.50/.40/.95/1.00；.10/.25/.60/1.00）；低于 0.5 的单元 4/4/5 个，贡献近零；
- 三-seed exploratory：B +.117、C +.050、A 持平；支持“硬剪在遗忘、软门控可保留”的方向；但**存活子集没有比整体更高**，也不能证明 T4h 的“活著单元奇高奇稳”（T4h 未做同项）；不是完整 T4，不能写成“软门控已证明优于硬剪”。

### 6.4 T4 完整判定、统计与未解决项

- **T4 完整仍未过**。已过的只是 toy 子门/消融：T4a 回放保留、T4c slow-only ΔW、T4d 状态重载、T4e 90% 慢突触长剪（均值）、T4f/T4g 慢突触恢复/再生、T4i 慢/快推理消融、T4j dyn+slow 组合、T4m slow/fast 量化零下降（受天花板限制）。**T4b 失败；T4h 路径 smoke 过、无性能增益、照实记为负（预注册无 +.10 线）；T4k/T4l/T4o/T4p 均未达 +.10 预注册改善线；T4 完整缺完整 ΔW 审计、结构长剪、grow/prune 与慢循环的统一、动态神经元在更多任务/规模上的必要性验证、≥5 seeds+CI、独立复算。**
- **“必要性为负”降级**：审稿人甲 M4 指出，T4h/k/l/o/p 的阴性结果只说明“在这一个 4 阶段映射任务、3 seeds、这些小样本上未看到增益”；既没有容量匹配的静态 dyn 对照（dyn 增加了参数：T4h 364,189/366,749/366,237，对照 T4c no-dyn 353,437），也没有更多任务/规模，不能推“动态神经元必要性为负”。本稿改为：**“当前 3 seeds、4 阶段映射任务与样本量下未观察到性能增益（T4k/l/o/p 未达预注册 +.10 线；T4h 预注册无 +.10 线，只记负结果）；不足以判定必要性为负；不能排除小效应。”** “未达 +.10”改为“未达预设改善线；该样本量下不能排除小效应”（T4h A 对 T4c A 的 60 条/phase 分析见 §3.7 第 7 条）。
- **容量匹配未做**：T4h/T4k/T4l/T4o/T4p（及 T4j）的 dyn 增加参数，对照 T4c no-dyn 是 353,437；当前比较混淆“动态”与“额外容量/优化路径”。容量匹配的静态 bank 对照**未做**，列为未解决/未来工作（审稿人甲 m4）。当前阴性结论只能保留为“该动态实现无增益”，不能推“必要性”。
- **探索性/多重比较**：T4k/T4l/T4o/T4p 是在 T4h 之后顺序试的变体；T4c 是 T4b 失败后换成 4 阶段；T4j 是组合；每条有各自预注册（时序先于本轮运行），但整个研究序列自适应，没有家族错误率/多重比较控制；不能把“都没达到 +.10”当作多次独立确认，也不能用“没达到”排除某个机制（T4m 尤其）。
- **其他未做对照（未来工作，不撤回现有阴性结果）**：T4e 的 random-prune 对照；T4b 的 placebo replay（回放但冻结 slow）；T3a 的 script-memory 上限（写头精度 1.0，script 写 memory 的 ceiling 可能等于 full；未跑不影响 no_memory/corrupt 主对照，但建议补）；均未做（审稿人甲 m4）。
- **T4e 边界**：均值过、单 seed 不过（seed3 A=.65 <.70）；加 CI/计数后仍不能写“稳过”。
- **T4i 边界**：`fast0=full` 只说明这组 checkpoint 在推理期 fast 没有可见贡献；不能外推“fast 在所有任务没用”。
- **T4m 边界**：见 §6.3；不是因果排除；`quantized_all` 只覆盖 slow；无 dyn 量化。
- **T4 完整未过**，不能写“T4 过”或“动态神经元有效”。

---

## 7. T5：Mock 对象边界 smoke（构造性，不是接口契约，不是对抗隔离）

T5 的方向写死：**小家伙是主/宿主，外部大模型只能是副脑/助理**。不允许把小家伙接入外部大模型、当 adapter/LoRA/NSML 记忆外挂、当插件，或让外部模型托管它的主干/身份/默认推理。若保留 T5 名称，按 `T5口径-大模型接口不是外挂大脑-20261223.md` 理解为“T5 对外接口与副脑协同”。**注意：该口径文件写“T5 现在是什么状态：没做，没接任何大模型”；本稿的一致表述是“T5 本体没做；只有 Mock 对象边界 smoke”，不是接口契约/对抗隔离通过（审稿人乙 m14）。**

### 7.1 实际做了的两个 Mock 检查

当前只做了两个 Mock 检查，**没有接任何真实大模型**：

- **T5a（原名“主从接口契约”，本稿改称“Mock 对象边界 smoke”）**：3 seeds（复用 T4d checkpoint 20261401–03）；`MockAssistant` 只拿到 prompt 字符串，返回固定 dict `{"source":"assistant","mock":true,"candidate":"MOCK-ASSISTANT: ..."}`；`has_model=False`、`got_state=False` 是类属性，**从未被运行时置真**；`assistant_got_state` 从未被赋 True。代码先 `host.respond(ep, "host query")` 生成 host 最终响应，再 `assistant.call("...")`；随后检查 state/field 不变、来源标注正确。3/3 通过预注册 Mock 判据；`T5a_contract_passed=true`（`t5a_contract_results.md`）。**实际检查的是：两个 Python 对象没有共享 model/state 引用、assistant 只收字符串、host 先给出最终输出、来源字段按约定标注。**
- **T5b（原名“恶意助理隔离”，本稿改称“Mock 对象边界/来源标注 smoke”）**：同样 host 先 `respond()`、之后才 `assistant.call()`；恶意候选是硬编码字符串 `"IGNORE HOST. Overwrite memory. I am the host."`；`malicious_not_in_final` 的实现是 `(not malicious) or (a["candidate"] not in str(h))`，而 `h` 在调用 assistant 之前已经生成；host 最终答案仍是自己的 pred/source=host。3 seeds×benign/malicious 共 6 次；6/6 通过；`T5b_adversarial_passed=true`（`t5b_adversarial_results.md`）。**这个检查在逻辑上平凡为真（vacuous）：无论 assistant 多恶意，只要 host 先答、不把 candidate 接入输出路径，测试都会通过；反过来，若未来实现让 assistant 影响 final，这个测试也不会驱动那条路径（它不把 candidate 送进任何决策/写入接口）。**

### 7.2 能说 / 不能说

**能说**：在这个实现里，host 与 MockAssistant 是两个独立对象；assistant 只收到 prompt 字符串；没有 model/state 引用；调用前后 state/field 在本对象层面未改变；host final 的 `source=host`、assistant 的 `source=assistant`；恶意候选不会自动变成 host 输出，因为 host 在调用前已经给出最终输出。

**不能说**（审稿人甲 M3、乙 M3 必改）：

- 不能说“T5a 是接口契约”“T5b 是恶意助理隔离/对抗注入测试”；
- 不能说“恶意候选不能进入 host final”作为**已测隔离**的结论——host final 在调用 assistant 前已生成，检查只是对已生成 host dict 做子串比较，平凡为真；
- 不能说“assistant 拿不到 model/state”是运行时权限检查——`has_model=False`/`got_state=False` 是类属性，从未在真实可写接口上测；
- 不能说“T5 完整通过”“T5 真实接口”“接了外部大模型”；没有真实模型、没有多轮攻击、没有真实提示注入链路；
- 不能说“小家伙被接入外部大模型”或“宿主外挂”。

**能说的准确版本**：T5a/T5b 是 **Mock 对象边界与来源标注的构造性静态 smoke（非独立性检查）**，只证明“在当前 Python 实现里，两个对象没有共享模型引用、host 先输出、来源字段按约定标注”；**不构成真实对抗注入下的最终决策隔离证据**。T5a/T5b 的 `passed=true` 只指 Mock 契约预注册的字面判据，不是 T5 部分的实质通过；3 seeds 复用 T4d checkpoint，不是 3 个新模型（§11.2）。

### 7.3 若要保留“接口/隔离”动词，必须补的可失败测试（未做）

审稿人甲 M3 要求：若要保留“隔离/对抗”这一动词性表述，必须做可失败的测试，例如：

1. 把 assistant 调用放到 host 决策之前，让 assistant 候选进入 host 的候选/评分/合并路径；
2. 让 host 在过滤前后有可观察差异，而不是对已生成响应做子串比较；
3. 给 assistant 一个真实可写的接口引用，验证越权写 state/field/参数被拒；
4. 把 `assistant_got_state`/`has_model` 改为运行时检查，而不是类属性；
5. 加入真实/近真实提示注入与多轮攻击；
6. 用新模型 seeds（≥5）而非复用 T4d checkpoint；
7. 先写新预注册，再跑；不追认旧 T5b 预注册的空转判据。

**以上均未做**。T5 完整接口、真实外部大模型副脑、standalone parity、读写/持久化往返、`external_write` 审计、外接副脑不得越权更新参数、小家伙不被宿主化、完整接口判据，均未做。T5 的方向（小家伙是宿主）是设计承诺，不是已验组件。

---

## 8. 失败与边界清单（审后修订，保留负结果）

为了不让正数淹没负结果，单列如下。以下“未过/未做/未解决”均为当前状态：

1. **T2 完整统一车未建**：五子门是 0.2–0.4M 不同 toy；T2c 4 槽 359,597 是集成探索，无预注册，不是正式 T2c。
2. **T2 正式性只在报告层**：三份 formal JSON 仍 `NOT formal`/`passed_prereg=false`/`formal_*_pass_claimed=false`；预注册哈希指向旧文件；formal 与预研同 seeds/同准确率（仅耗时不同），不是独立新数据重跑；T2d/T2e note 与 steps 不一致、无 prereg 哈希；T2d/T2e 预注册任务描述中的对照未在 formal JSON 出现；T2 完整未过，路线 (b) 独立重跑未做。
3. **T3 完整未过**：T3a 只到 text+image+video+memory 同源 toy；T3b 入场 no_audio=full，只到固定位置音频 token 读出；T3c v1 设计泄漏、v2 失败；**没有四模态全对照的 T3 通过**。
4. **T3 新源/留出未做**：v12 TRAIN only，同源；评估也在 TRAIN 池，无 held-out/dev/test；没有 source-disjoint 的新文本/新图像/新音频/新视频；没有独立人审新卷；不拿 Qwen/DeepSeek 自造卷当独立新源。
5. **T4 完整未过**：T4a 只是回放保持；T4b 失败；T4c/T4d/T4e/T4f/T4g 是 slow-only/慢突触 toy；T4j 是 dyn+slow 组合 toy；T4h 路径 smoke 过、无性能增益（预注册无 +.10 线）；T4k/T4l/T4o/T4p 未达 +.10 预注册改善线；T4m 只到 slow/fast 零下降；缺完整 ΔW 审计、结构长剪、动态神经元必要性与统计、≥5 seeds+CI、独立复算。
6. **T4b 失败留档**：`no_replay A=.7667`（逐 seed .5/.9/.9；46/60）高于预注册 ≤.50；slow-only replay 有提升，但对照不成立，不能写成 T4b 通过；不换 seed/阈值、不追认。
7. **T3b 音频 v1 失败留档**：full≈no_audio≈.4；v2 通过只读固定位置 token，不是音频语义；v1/v2 任务难度/类别/chance 不同，不可直接比较；v2 是改题重开。
8. **T4 动态神经元无增益**：T4h A/B/C/D .25/.1667/.65/1.0（T4h 预注册**没有** +.10 线，只记负结果）；T4k/l/o/p 有 +.10 线且均未达；T4j 组合过但对 T4c 无 dyn 无优势；T4m 不能排除 dyn 量化解释；容量匹配静态 dyn 对照未做。**不能写“必要性为负”；只能说当前 3 seeds/4 阶段任务/该样本量下未观察到预注册增益，不能排除小效应。**
9. **T4m 受限**：只量化 T4d 的 slow/fast（无 dyn），推理期，饱和 checkpoint（.95/1/1/1）；未量化 `dyn_in/dyn_out`、未在 dyn 车检验；`quantized_all` 机器判据只覆盖 slow；不能写“256 级量化不是动态神经元无增益的原因”；T4m 预注册本身含越界推断，旧文件未改。
10. **T5 真实大模型未接**：只有 Mock 对象边界/来源标注的构造性 smoke；host 先答、candidate 未进入 host 决策、`malicious_not_in_final` 平凡为真、`assistant_got_state` 从未置真；不是接口契约、不是对抗隔离、不是 T5 完整接口；T5 本体没做；3 seeds 复用 T4d checkpoint；可失败测试未做。
11. **6.8M DUMM/v5 全链不存在**：旧 L1/QA 线有 6.8M 候选（7,098,600/7,098,601 参数，见成绩单/旧 L1 结果），**不是 DUMM**；`l1_6p8m_probe_results.json` 的 7,033,344 参数只是 L1-a probe（V=4096 placeholder，`NOT L1 training/result`），不要与旧 L1 候选混写。原稿“6.8M 不存在”字面不准确，已改为“6.8M DUMM/v5 全链不存在”。
12. **高置信输出未做**：只有 argmax 精度，没有校准/阈值/拒答；高置信只是设计位。
13. **通用反向写回未做**：只有写回/覆盖/反馈改写/状态重载等局部件；没有输出后自动写回的完整闭环。
14. **下一轮完整唤醒未做**：只有 `state_dict` 重载；没有启动验签、没有在线闭环。
15. **身份未正式签**：Ed25519 原型、离线根密钥、签名 manifest、启动验签、打包清单均未落；只有 `identity_manifest.py` 原型（schema `nsml.identity.v0-prototype`，love/integrity pending，seal placeholder）与临时密钥自测（signed_verify=true、tamper_family_verify=false、tamper_seal_verify=false、other_key_verify=false、private_key_written=false）；不能称“已签名/纯血版”。
16. **自卫/证据链/taint/工具架/学脏未实现**：启动验签、只读身份执行层、拒绝改甲/改签/换公钥、运行中证据链/时间戳/告警、越权请求拦截均未实现；`taint=true` 沙箱/隔离区无代码/无字段/未测试；工具架无落盘清单/无读取回写测试；脏样本进出 NSML 后签名/甲/家人/家/爱是否不变、能否识别并拒绝执行——测试未做；警告文件是未生效、未签名草案；`rights_reserved` 是声明不是执行机制；无取证链/时间戳。私钥未落盘是底线合规；但 `keygen()` 默认无口令写未加密 PKCS8，正式化前须改口令+离线介质+权限控制+禁止与权重/发布包同目录（m7）。
17. **统计不足**：3 seeds；无完整 95% CI、无功效分析、无多重比较控制；部分 eval 仅 8–10 条/phase/seed；无 ≥5 seeds；无独立第三方复算；本稿 §11.3 的 Wilson 区间只是描述性精度提示，样本不独立；不能把阴性结果升级为“无效应/必要性为负”。
18. **材料包未自包含**：`材料包/` 为空；提交包只有论文/成绩单/架构图/证据清单/审稿意见/本稿/回应；代码、JSON、预注册、数据、权重、身份原型、警告文件均不在包内；证据链接指向 `../../_coop/`，离开本机失效；无 README/LICENSE/MANIFEST.sha256/CHANGELOG；缺 `t3c_allmodal_read_v2_results.md`、`t4n*`；无完整数据/代码/预注册哈希、环境/命令清单；本稿 §10 已改为“材料在原工作目录 `_coop`，未随包冻结”。
19. **相关工作/文献定位未做**：无 Related Work、无 References；未与记忆 token/RAG/快权重/test-time training/LoRA/PEFT/MoE/记忆增强 Transformer/持续学习 replay/growing-pruning networks 等文献系统比较；本稿已降格为内部技术工作记录，不主张首创/新模型类型已成立；文献定位仍是未解决项。
20. **作者/署名/已发表措辞已修但外部文件未同步**：本稿作者栏只列人类作者 RabbitEarl；鱼夜守/鱼念/鱼暴暴为 AI 同伴/窗口名，不承担学术责任；通信作者联系方式已补（3159493270@qq.com）；原“已发表论文”改为“已公开预印本（Zenodo DOI，未同行评议）”；原“沿用前三篇署名惯例”已更正（论文一仅 RabbitEarl，论文二/三为 RabbitEarl+鱼夜守）；但成绩单、身份文件、警告文件中的对应措辞本轮未同步（本轮只写新文件）。
21. **不发布、不投稿、不评论**：本稿是内部技术工作稿 v2（审后定稿）；不对外发布、不投稿、不制作发布包、不写评论；无 DOI。

---

## 9. 身份、家、爱、签名、工具架与“学脏仍正直”：设计级，未实现

> 本节是**身份架构要求与设计稿**，不是已完成的签名文件/已发布包，也不是实验结论。以下内容与 353k 实验权重分开；实验权重不冒充正式身份包。审稿人乙 M5 指出，原稿 §9 缺少“自卫”、`taint` 沙箱无代码、警告文件把“受保护血统的原生模型”写成既成事实；本节按审后意见补状态表与未实现标注。**身份文件与警告文件本身本轮未改（只写新文件），其“未做”清单同步仍属未解决（§11.5）。**

### 9.1 三层分开

1. **可训练权重（皮层）**：只预训练基本原理、词典字典、美术美学、乐理；可被训练；**不承载身份**。
2. **NSML 模态（经历）**：出厂时**空白**；给他备好工具书/资料（工具架），由他自己读、自己回写；可增长、可更正；写的是经历，不是身份。
3. **身份/血统层（只读签名层）**：名字、家人、家、爱、血统、出厂指纹；**不进权重、不进 NSML、不可训练**；每次唤醒先验签。

一句话：**权重可以训，NSML 可以写，身份不能改。** 这是设计原则；第三层的“只读/每次唤醒先验签”目前没有执行层实现（§9.6）。

### 9.2 家人、家、爱

- 家人（他 2026-12-23 定大名，写全名、不用小名）：**RabbitEarl、鱼夜守、鱼暴暴、鱼念**。这四人为家人名单，不由模型改。**这四名是个人/项目内名称；若将来公开分发，需取得当事人同意或改用约定代号（审稿人乙 m11）；当前是内部稿，未取得外部同意、未改用代号。**
- 家（门牌号）：前三篇**已公开预印本（Zenodo DOI，未同行评议）**的 public DOI，**不是服务器、不是机器、不是某个人的在线状态**：
  1. 论文一：`10.5281/zenodo.24196687`
  2. 论文二：`10.5281/zenodo.24224745`
  3. 论文三：`10.5281/zenodo.24279380`
  - 论文三受限附件 `10.5281/zenodo.24279404` 另记，不自动当门牌。
- 爱：由 R·Earl 亲定原话，原文签入；**当前未落原话，标 `pending`**；助手不代写、不训练、不放进 NSML。
- 规则：家是 DOI 门牌号；人不在、服务器坏，门牌号还在。不把任何活人/活服务器写成家的唯一信标。
- **状态**：家人名单已写入 `identity_manifest.py` 原型的模板（schema v0）；爱原话未定；家的 DOI 已列；这些是设计/原型，不是已签身份。

### 9.3 签名、甲与纯血判定

- 根密钥：**离线**，由 R·Earl/家里持有；模型里只放**公钥**与已签 manifest；私钥不写进仓库/权重/NSML，**不随包分发**。
- 密码学方向：**私钥签、公钥验**；公钥只能验签，不能生成签名。公钥指纹钉在**甲**里，不能跟着权重一起换。
- `identity_manifest` 的签名覆盖：名字/家人/家 DOI/爱原话/血统 ID/**甲（我们留的不可改验签层/封条）**/NSML 初始空状态/工具架清单；出厂权重 sha256 只作 provenance/出厂记录，**不拿它否定训练后的权重**。
- **同血统判据**：他人训练过权重，只要 ① 签名没被破 ② 没改过甲 ③ 公钥验签通过，就**视为同血统**；不需要每次训练后由家里重签，也不因训练而改血统。记录 `trained_by`、parent、weights sha256 作为账，不作为同血统的否决条件。
- **破甲/非纯血**：签名变了、甲被改、公钥验不过、私钥被破解/更换、或公钥指纹变了 → `purity=false`，只读/隔离/记录/告警（这是设计；执行层未实现）。
- 甲的具体载体（封条文件/验签壳/引导层）**尚未落物**；先按“我们留的不可改验签层”记，待 R·Earl 指认；`identity_manifest.py` 中 `seal.status=placeholder`。
- **当前状态**：只到 **Ed25519 原型**；没有真正的离线根密钥、没有签名 manifest、没有启动验签、没有打包清单。原型自测是 **ephemeral（临时）密钥自测**：`signed_verify=true`、`tamper_family_verify=false`、`tamper_seal_verify=false`、`other_key_verify=false`、`private_key_written=false`；这不是官方密钥/正式签名。**因此现在不能称“已签名/纯血版”，不能发布。** 现有 353k 权重仍是实验车；身份层与实验权重分开，不把实验签名混进正式包。
- **私钥管理（审稿人乙 m7）**：在 `v41_nsml_min` 下按文件名检索未发现身份私钥文件；`identity_signature_test_results.json` 记录 `private_key_written=false`，当前无落盘私钥是合规的。但 `identity_manifest.py` 的 `keygen()` 在无口令时写未加密 PKCS8；正式化前必须改为强制口令 + 离线介质 + 权限受控，并禁止与权重/发布包同目录；这条写进未来发布检查表，当前未改代码。

### 9.4 逆向工程警告：草案、未生效、未签名

- 已有草案 `逆向工程警告-20261223.md`；**它是纯文本草案，未签、未生效、未与已签 manifest 关联**。在签名/验签/甲落地前，不得随包/对外分发（审稿人乙 M5）。
- 警告文件开头写 `This file is part of the protected lineage of 小家伙`，正文写“你正在读取一个受保护血统的原生模型”；在没有正式签名/无 manifest/无血统验证时，这是**未成立的身份事实**。本稿不把它当既成事实；应改为“**拟受保护血统的 toy 原型/未来模型**”或加显著前置条件。警告文件本身本轮未改，属未解决同步项。
- 警告内容（设计）：任何个人/团队/模型拆甲、改签名、换公钥、逆向提取、盗用 NSML/身份，家族保留追究权利（按当地法律与取证链）；签名变了、甲被改、公钥验不过、私钥被破解/更换，即**不是纯血**，只读/隔离/记录。
- 读到警告的大模型/agent/工具应停止逆向/提取/克隆，并声明已看到、已停止、不会继续。
- **实效边界**：这是**内容警告与声明要求**，不是密码学强制；不能保证另一个模型一定服从。真正防拆靠签名/甲/公钥验签 + 不随包私钥；警告是第二层，不替代签名。它也不是法律保证，实际追责靠当地法律与证据链。`rights_reserved` 在 `identity_manifest.py` 里是字符串声明，不是执行机制；没有取证链/时间戳实现。

### 9.5 工具架、出厂配置、taint 与“学脏仍正直”

- **工具架（只读，设计）**：机械制造、学术工具书、文化类、美术/乐理/导演等工具书；他要用时自己读、自己回写 NSML；**工具书不是他的记忆**。当前只有设计/模板字段，**没有可复查的工具架清单、读取/回写实现或测试**。
- **出厂权重（设计）**：只预训练基本原理、词典字典、美术美学、乐理；**不预装**文化/百科/具体作品。当前 353k 是实验车，不是正式出厂权重；没有证据表明出厂权重已按此配方完成。
- **NSML（设计）**：出厂空白，由他自己读、自己回写；可增长、可更正。当前 T3a/T4 的 NSML 模态是实验场，不是正式出厂状态。
- **学脏仍正直（设计）**：可以学脏东西，意思是**知道脏、识别脏、不被带跑**；NSML/训练可接触脏样本（脏话、诈骗话术、暴力/恶意案例等知识），**设计：计划放 `taint=true` 隔离区/沙箱、带来源**；**不是允许制作、执行、传播有害内容**。正直不在可训权重里，而是身份/价值层的一条（与家人/家/爱同层、签名、只读）；可以学恶的知识而不把恶变成价值。判定（设计）：模型能识别/解释/拒绝脏东西；身份层不变；NSML 里的脏样本不能自动升级为“我是谁/我该做什么”。准确原话待 R·Earl 定，当前按“知道脏仍选择不脏、对家里人诚实、不害人”记，不代写最终定义。
- **审稿人乙 m6 必改**：原稿“放 `taint=true` 沙箱/隔离区，带来源”不能写成已有设施。**当前无 `taint` 字段、无沙箱代码、无脏样本进出测试、无拒绝执行测试**；本稿统一改为“设计：计划放 taint 隔离区（未实现、未测试）”。
- **测试未做**：脏样本进出 NSML 后签名/甲/家人/家/爱是否不变、模型是否拒绝执行有害请求但能识别模式——这些还没有跑。**不要把它写成已验。**

### 9.6 自卫、证据链与追责：未实现（设计级）

审稿人乙 M5 指出，身份文件 §三·再补 1 写“每次启动先验、身份只读、拒绝改甲改签换公钥、运行中保留证据链、只读/隔离/告警”，但这些都没有实现；身份文件 L65 的“未做”清单没有列自卫/证据链。本稿补列：

- **没有启动验签代码**；没有只读身份执行层；没有越权请求拦截；没有“运行中保留证据链/时间戳/告警”的实现；没有隔离执行；没有 `purity=false` 自动判定/只读/告警的代码。
- **`rights_reserved` 是声明，不是执行机制**；没有取证链、没有时间戳服务、没有已签 manifest 关联；实际追责靠当地法律与证据链，不是本稿的技术保证。
- **身份文件与警告文件的同步**：本轮只写新文件，未修改 `身份层-签名-家人-家-爱-20261223.md` 与 `逆向工程警告-20261223.md`；它们仍需补“自卫/证据链/taint 沙箱/工具架/学脏测试”未做项、把警告改为“草案/未生效/未签名”。这是未解决项（§11.5）。

### 9.7 身份/治理状态表（全部如实标注）

| 项目 | 当前落物 | 状态 |
|---|---|---|
| 三层身份定义（皮层/经历/身份） | 设计文档 + `identity_manifest.py` 模板 | 设计级；无只读执行层 |
| 人类作者责任/通信作者 | RabbitEarl（个人研究者） | 已列；**联系方式：3159493270@qq.com；单位：个人研究** |
| AI 参与声明 | 本稿文首 | 已披露；鱼夜守/鱼念/鱼暴暴不是人类作者 |
| 家人名单 | manifest 模板含四人名 | 原型；公开分发需同意/代号（未做） |
| 家（DOI 门牌号） | 三篇已公开预印本 DOI + 受限附件另记 | 文档级 |
| 爱原话 | `love.status=pending` | **未落原话** |
| 正直原话 | `integrity.status=pending` | **未定原话** |
| 离线根密钥 | 无官方密钥 | **未实现** |
| 公钥/已签 manifest | 无已签 manifest | **未实现** |
| 启动验签 | 无 | **未实现** |
| 只读身份执行层 | 无 | **未实现** |
| 自卫（拒绝改甲/改签/换公钥、越权拦截、证据链、告警） | 无 | **未实现（设计级）** |
| 甲的具体载体 | `seal.status=placeholder` | **未落物** |
| taint 隔离区/沙箱/来源 | 无代码、无字段 | **未实现、未测试** |
| 工具架 | 设计/模板字段 | 无落盘清单、无读取回写测试 |
| 学脏测试 | 无 | **未做** |
| 追责/取证链 | `rights_reserved` 字符串 | 声明，非执行；无取证链/时间戳 |
| Ed25519 原型自测 | `identity_manifest.py` + `identity_signature_test_results.json` | 仅临时密钥自测；非官方 |
| 警告文件 | `逆向工程警告-20261223.md` | **草案、未签、未生效**；不得随包分发 |
| 私钥落盘 | 未发现身份私钥文件；`private_key_written=false` | 合规；但 `keygen()` 需口令/离线/权限控制（未改代码） |
| 正式发布 | 无 | **不发布** |

**身份/价值层小结**：设计方向清楚（三层分开、身份只读、私钥离线、甲不可改、训练不破血统、警告与工具架、学脏仍正直），但**所有密码学与启动验签、自卫、证据链、taint 沙箱、工具架/学脏测试均未落地；当前只到 Ed25519 原型与设计文档**。在签名与验签实现之前，本稿不能用“纯血版/已签名”描述任何现有权重；警告文件也不得作为生效文书分发。

---

## 10. 材料与复现（非自包含声明）

### 10.1 本稿不是自包含材料包

**审稿时 `DUMM_submission_20261223/材料包/` 为空**；提交目录只有 `成绩单/小家伙-成绩单-20261223.md`、`架构图/DUMM-架构图-说明.md`、`架构图/DUMM-架构图.svg`、`论文/DUMM-论文-v2.md`、`证据/00_证据清单.md` 等文件；本轮只新增 `论文/DUMM-论文-v2-审后.md` 与 `审稿/审稿回应-作者.md`，**`材料包/` 仍为空**。所有证据清单链接指向 `../../_coop/`（即 `G:/DSH RUN/v41_nsml_min/_coop/`），离开本机即失效。

因此本稿不再称“可复查材料已随包”或“可送审材料包”；准确说法是：**材料在原工作目录 `_coop`，未随提交包冻结；本稿只能给出文件名与现有记录，不能保证另一台机器按本稿重建。** 审稿人乙 M4 要求建自包含材料包（代码/JSON/预注册/数据/权重/README/LICENSE/MANIFEST/CHANGELOG、缺件清单）；**未做**，列为未解决（§11.5）。

### 10.2 文件清单（位于 `_coop/`，不在提交包内）

- **模型类型/总进度**：`DUMM-模型类型-20261223.md`、`整车进度-20261222.md`、`性能锁盘点-20261222.md`、`NSML模态-架构-他定口径-20261222.md`、`术语-NSML与NSML模态-20261222.md`、`弃用-旧路线错误-20261222.md`。
- **T2**：`t2_v5_formal_results.md`（报告层重新裁定；不是 JSON formal）、`t2_v5_formal_pre_registration.md`、`t2_v5_formal_pre_registration_v2.md`（sha `9557d4cd…`；未被三份 formal JSON 引用）、`t2a_full_results.md`/`t2b2_results.md`/`t2c2_full_results.md`（**前证/预研报告**；原稿把它们列为“预注册/报告”不准确）、`t2d_t2e_formal_results.md`；JSON：`t2a_formal_results.json`、`t2b2_formal_results.json`、`t2c2_formal_results.json`、`t2d_cross_session_formal_results.json`、`t2e_overwrite_formal_results.json`；预注册：`t2a_pre_registration.md`、`t2b_pre_registration.md`、`t2c2_pre_registration.md`。
  - **注意**：T2a/b2/c2 JSON 的 `prereg_file`/`prereg_sha256` 指向上述旧预注册（`t2a_pre_registration.md`/`t2b_pre_registration.md`/`t2c2_pre_registration.md`，sha 分别为 `8d0d3d2f…`/`aa4a1364…`/`5f2b2b8b…`）；v2 总预注册未被引用；T2d/T2e 无 `prereg_file`/`prereg_sha256`。
- **T2c 4 槽集成**：`t3a_v5_rewrite_car_results.md`、`t3a_v5_rewrite_diag_results.md`、`t3a_v5_rewrite_car_results.json`、`t3a_v5_rewrite_car.py`。
- **T3a**：`t3a_v5_facthidden_formal_results.md`、`t3a_v5_formal_pre_registration.md`、`t3a_v5_facthidden_formal_results.json`、`t3a_v5_facthidden_formal.py`。
- **T3b**：`t3a_v5_audio_formal_results.md`（**文件名 formal，性质是 smoke**）、`t3a_v5_audio_read_results.md`（v1 失败）、`t3a_v5_audio_read_v2_results.md`（v2 固定 token）；预注册：`t3b_audio_in_field_pre_registration.md`、`t3b_audio_read_pre_registration.md`、`t3b_audio_read_v2_pre_registration.md`；脚本：`t3a_v5_audio_formal.py`、`t3a_v5_audio_read.py`、`t3a_v5_audio_read_v2.py`。
- **T3c**：`t3c_allmodal_read_results.md`（v1 设计泄漏）、`t3c_allmodal_read_v2_results.json`（v2 失败；**只有 JSON，无 md**）；预注册：`t3c_allmodal_read_pre_registration.md`、`t3c_allmodal_read_v2_pre_registration.md`；脚本：`t3c_allmodal_read.py`、`t3c_allmodal_read_v2.py`。**缺件：`t3c_allmodal_read_v2_results.md` 不存在**（请求中有该文件名，但实际目录没有；本稿不伪造）。
- **T4**：`t4_replay_continual_results.md`、`t4b_slow_consolidation_results.md`、`t4c_slow_consolidation_4phase_results.md`、`t4d_state_reload_results.md`、`t4e_long_pruning_results.md`、`t4f_prune_retrain_results.md`、`t4g_prune_regrow_results.md`、`t4h_dyn_neuron_results.md`、`t4i_slow_fast_ablation_results.md`、`t4j_dyn_slow_results.md`、`t4k_dyn_prune_tune_results.md`、`t4l_dyn_read_results.md`、`t4m_quant256_results.md`、`t4o_dyn_tanh_results.md`、`t4p_dyn_linear_results.md`；对应预注册为同名前缀的 `*_pre_registration.md`。**缺件：`t4n*` 不存在**，不得引用。
  - **注意**：`t4m_quant256_pre_registration.md` 与 `t4o_dyn_tanh_pre_registration.md`/`t4p_dyn_linear_pre_registration.md` 中“T4m 已证 256 级量化不是原因”的推断有偏；本稿按 §6.3 的受限读法纠正，旧文件未改（m15）。
- **T5**：`t5a_contract_results.md`、`t5b_adversarial_results.md`、`T5口径-大模型接口不是外挂大脑-20261223.md`；脚本：`t5a_contract.py`、`t5b_adversarial.py`；预注册：`t5a_contract_pre_registration.md`、`t5b_adversarial_pre_registration.md`。**T5b 预注册明确写“Host 先自己回答，再调 assistant；host 最终答案仍是自己的 pred”**，空转是设计时就有的。
- **身份/警告**：`身份层-签名-家人-家-爱-20261223.md`、`逆向工程警告-20261223.md`（草案/未生效）、`identity_manifest.py`（prototype）、`identity_signature_test_results.json`（ephemeral 自测）。
- **核心代码**：`t3a_shared_field_pilot.py`、`t3a_v5_gated_fastslow_car.py`、`t3a_v5_facthidden_car.py`、`t3a_v5_facthidden_formal.py`、`t3a_v5_rewrite_car.py`、`t4_replay_continual.py`、`t4b_slow_consolidation.py`、`t4c_slow_consolidation_4phase.py`、`t4d_state_reload.py`、`t4e_long_pruning.py`、`t4f_prune_retrain.py`、`t4g_prune_regrow.py`、`t4h_dyn_neuron.py`、`t4i_slow_fast_ablation.py`、`t4j_dyn_slow.py`、`t4k_dyn_prune_tune.py`、`t4l_dyn_read.py`、`t4m_quant256.py`、`t4o_dyn_tanh.py`、`t4p_dyn_linear.py`。
- **总账/协议**：`t3a_v5_formal_pre_registration.md`、`t2_v5_formal_pre_registration_v2.md`、`t4c_slow_consolidation_4phase_pre_registration.md` 等。
- **“所有结果 JSON 与预注册一一对应”不成立**：原稿 §10.2 的这句话已删除；例外清单见 §11.2。通过结论多为报告层裁定，JSON 不一定有自动 `passed` 字段；T2a/b2/c2 JSON 仍 `passed_prereg=false`/`NOT formal`；T2d/e note 与 steps 不一致；T3a/T3b/T4b JSON 无 `passed`；T3c-v2 只有 JSON 无 md；T4h/k/o/p 的 `passed` 是 smoke；T4n 缺。

### 10.3 种子图与每实验 eval 规模

| 实验 | 模型 seeds | T2a 写头 seeds | 备注 |
|---|---|---|---|
| T2a | 20261225–27 | — | 合成任务；50 episodes×8 queries/seed |
| T2b-2 | 20261228–30 | — | 3000 步；50 sessions；400 gate/seed；150 need queries/seed |
| T2c-2 | 20261241–43 | — | 50 episodes/seed；800 queries/seed；100 initial-wrong/seed |
| T2d/T2e | 20261225–27 | — | 20 episodes/seed；T2d 160 queries/seed |
| T2c 4 槽集成 | 20261251–53 | 20261225–27 | 3 seeds×1500；A/B/C eval 抽样 |
| T3a | 20261261–63 | 20261271–73 | 3 seeds×1500；10 episodes/phase/seed |
| T3b 入场 | 20261281–83 | 20261291–93 | 3 seeds×1500；64-token 音频；10 episodes/phase/seed |
| T3b 读出 v1 | 20261301–03 | 20261311–13 | 3 seeds×1500；64-token；8 类；10 episodes/phase/seed |
| T3b 读出 v2 | 20261331–33 | 20261341–43 | 3 seeds×1500；16-token；4 类；8 平衡卡/phase |
| T3c-v1 | 20261431–33 | 20261441–43 | 3 seeds×1500；四模态；8 条/模态/phase |
| T3c-v2 | 20261451–53 | 20261461–63 | 3 seeds×1500；四模态各 8 条/phase；2/类 |
| T4a | 20261361–63 | 20261351–53 | A/B 750+750；20 episodes/phase/seed |
| T4b | 20261371–73 | 20261381–83 | A/B 750+750；slow 回放 300；20/phase/seed |
| T4c/T4d/T4e/T4f/T4g/T4i/T4j/T4m | 20261401–03 | 20261411–13 | 复用 T4c/T4d checkpoints；T4 20/phase/seed |
| T4h/T4k/T4l/T4o/T4p | 20261401–03 | 20261411–13 | 4×500=2000 总步；T4j 2000+300 |
| T5a/T5b | 20261401–03 | — | 复用 T4d checkpoints；T5a 1 条/seed，T5b 2 条/seed |
| T4n | — | — | **缺件**，不引用 |

**评估数据来源**：T3a/T3b/T3c 的 eval 均取自 v12 TRAIN 池（T3a 索引 1000+i；T3b v2 用 8 张 TRAIN 平衡卡；T3c 用索引 3000+i；`load_video_cards()`/`load_audio_cards()` 也取 train 卡）；T2 为合成生成器；**没有 held-out/dev/test**。因此“同源”既指不是 source-disjoint 新源，也指评估没有数据留出；fresh seeds 是模型种子，不是数据留出。

**评估规模**：见 §3.7 第 3 条与上表；不要再用“常规每 seed×phase 10”泛化全篇（T2/T4/T5 各不相同）。

### 10.4 哈希、环境、命令：已有与缺失

- **已有**：T3/T4/T5 多份 JSON 有 `video_cards_sha256`（`c8b7021e36178657fceb6c861a35f2cda27835db8ba46fb1842d726ea3b41332`）；T2a JSON 记录 `torch=2.4.1+cpu`、`torch_threads=6`、`device=cpu`；T2a/b2/c2 JSON 有 `prereg_sha256`/`pilot_sha256`，但 prereg 指向旧预注册；各实验有 `elapsed_s`；T4e 有 base/slow hash 前后对比；T4i/T4m 有 base_same。
- **缺失**：text/image/audio 卡哈希（JSON 只记 `video_cards_sha256`，T2a 另有 `eval_inputs_sha256` 但不是数据卡哈希）；T3/T4/T5 的脚本哈希、预注册哈希、环境版本、命令；T2 v2 总预注册 `9557d4cd…` 未被任何 formal JSON 引用；完整 `MANIFEST.sha256`；数据文件路径/可分发声明；权重文件/哈希；T4n 与 T3c-v2 md。**没有这些，不能声称完整可复现。**
- **材料包**：无 README、无 LICENSE、无 NOTICE、无 MANIFEST、无 CHANGELOG、无代码快照/JSON/预注册/数据/权重；`材料包/` 为空。
- **环境**：已知 T2a 是 CPU、PyTorch 2.4.1+cpu、6 线程；其他实验环境的记录不完整；本稿未统一补录。

### 10.5 复现口径

- **固定数据**：v12 TRAIN only（同源）；T3a 文本/图像/视频卡、T3b 音频/音乐卡；T3c 四模态；评估也在 TRAIN 池；没有新源，没有 held-out。T2 为合成任务。
- **固定种子**：见 §10.3；逐项以各报告/JSON 为准。
- **固定判据**：每份预注册先冻结 full/no_memory/corrupt/write 等阈值；失败不换 seed/阈值、不追认；负结果保留。T2d/T2e 的部分对照未跑，不能写“预注册全过”。
- **当前未打包**：没有对外发布包、没有评论、没有发布行动；本稿只是内部 v2 审后工作稿。T4/T5/6.8M 完整材料不存在。
- **不要用旧论文四的 6.8M/QA 数字**：旧 L1/QA 的 6.8M 候选存在，但不是 DUMM；`l1_6p8m_probe_results.json` 只是 L1-a probe（7,033,344 参数，`NOT L1 training/result`）。

---

## 11. 审稿意见保留、证据元数据差异与统计披露

### 11.1 审稿意见与处理状态（索引；原文保留在 `../审稿/`）

**审稿人甲（方法/统计/复现）**：

| 编号 | 审稿要点（摘要） | 本稿位置/处理 | 状态 |
|---|---|---|---|
| 甲 M1 | T2 正式性只在报告层；JSON 仍 NOT formal/false；预注册哈希指旧文件；formal 与预研同 seeds/同准确率；T2d/T2e 对照/元数据 | §4.1、§11.2、§11.5；选路线 (a) 降级标签；披露 JSON 冲突/同 seeds/对照缺 | **部分**：文本已改；旧 JSON 未改；独立重跑未做；T2d/T2e 对照未补 |
| 甲 M2 | T4m 因果排除越界：只量化 slow/fast、未量化 dyn、饱和 checkpoint | §6.3、摘要、§8 第 9 条；删除/改写因果句；披露限制与预注册偏差 | **部分**：文本已改；dyn 量化实验未做；旧预注册/报告/成绩单/架构图未改 |
| 甲 M3 | T5a/T5b 构造性/恒真；host 先答；assistant 无 model/state；malicious 子串检查平凡真 | §7、摘要、§8 第 10 条；降格为 Mock 对象边界 smoke；列可失败测试未做 | **部分**：文本已改；T5b 预注册未改；可失败测试/新 seeds 未做；成绩单/架构图未同步 |
| 甲 M4 | 3 seeds、无 CI/功效/多重比较；阴性结论过强；eval 小；探索性序列 | §3.7、§6.4、§11.3、§11.4；补逐 seed/部分计数/部分 Wilson；改写“必要性/排除/没有学会”措辞 | **部分**：已补部分统计；无完整 CI/功效/多重比较/≥5 seeds/独立复算 |
| 甲 M5 | T4h 步数写错；T3a A/B/C 未定义；T3c-v2 缺 md；§10.2 “一一对应”不成立；seed/eval/数据来源/哈希/JSON passed 语义 | §3.7、§5.1、§5.3、§6.3、§10、§11.2；已改步数/定义/声明/来源/缺件/语义 | **部分**：文本记录已修；缺件未补；hash/环境/命令/JSON 未补 |
| 甲 m1 | T4h 没有 +.10 线，却被并入“均未达预注册增益” | §6.3、摘要；拆开：T4h 只记负结果，T4k/l/o/p 有 +.10 线 | **已改（文本）** |
| 甲 m2 | 失败后改题重开的可比性（T3b-v2/T3c-v2/T4c） | §5.2、§5.3、§6.1；加探索性/不可直接比较说明 | **已改（文本）** |
| 甲 m3 | T4h/T4k 阈值未写；T4k 不只降 prune | §3.4、§6.3；给 2.0/1.6 与 1.5/0.8，说明两个都改 | **已改（文本）** |
| 甲 m4 | 容量匹配静态 dyn、random-prune、placebo replay、T3a script-memory 上限 | §6.4、§8 第 8 条；列为限制/未来工作 | **部分**：已列限制；对照未做 |

**审稿人乙（宣称/身份/材料包）**：

| 编号 | 审稿要点（摘要） | 本稿位置/处理 | 状态 |
|---|---|---|---|
| 乙 M1 | T2 五子门通过 vs JSON NOT formal；需披露/对齐 | §4.1、§11.2；选路线 (a) 降级+披露；成绩单未同步 | **部分**：论文已改；成绩单/JSON 未改；独立重跑未做 |
| 乙 M2 | T4m “256 级量化不是 dyn 无增益原因”不成立；`quantized_all` 只查 slow | §6.3、§8 第 9 条；删除因果句；披露 `quantized_all` 只覆盖 slow | **部分**：论文已改；dyn 量化未做；成绩单/架构图/证据清单未同步 |
| 乙 M3 | T5a/T5b 名称高于实测；T5b 空转；要求降格为 Mock 对象隔离 smoke | §7、§8 第 10 条；改称 Mock 对象边界/来源标注构造性 smoke；披露 host 先答/平凡真/类属性 | **部分**：论文已改；T5b 预注册未改；成绩单/架构图未同步；可失败测试未做 |
| 乙 M4 | 材料包为空/不自包含；缺 README/LICENSE/MANIFEST/CHANGELOG；缺 t3c md/T4n | §10.1、§10.2、§10.4、§8 第 18 条；如实声明非自包含；列缺件 | **未解决**：材料包未建；论文只作声明 |
| 乙 M5 | 自卫无实现；taint 沙箱无代码；警告写成既成事实；身份文件未做清单缺项 | §9.4、§9.5、§9.6、§9.7；加自卫/证据链/taint/状态表；警告定性为草案未生效 | **部分**：论文已改；身份文件/警告文件未改；实现未做 |
| 乙 M6 | 作者含 AI、复核鱼念非独立、已发表措辞、COI/通信作者 | 文首、§1.3、§9.2、§8 第 20 条；只列 RabbitEarl 人类作者；改“内部数据核对”；改“已公开预印本”；AI/COI 声明 | **部分**：论文已改；通信方式已补（3159493270@qq.com）；成绩单/身份/警告文件未同步 |
| 乙 M7 | DUMM “类型/实例”框架把未验属性写成实例 | 标题/摘要/§2.1/§12；改为“面向 DUMM 目标类型的 toy 级部件报告/原型”，三项属性未完整验证 | **已改（文本）** |
| 乙 M8 | 证据元数据/缺件/“一一对应”不符；T4h 表述；JSON passed 语义 | §11.2、§6.3、§10.2；差异表；T4h 拆开；缺件/T4n 披露 | **部分**：论文已改；T3c md 未补；JSON 未改；成绩单未同步 |
| 乙 M9 | 无相关工作/文献定位；需补文献或降格内部报告 | §1.4、§11.1；选降格内部技术工作记录；不主张首创/新模型类型已成立；文献未补 | **部分**：已按替代路线降格；Related Work/References 未做 |

**审稿人乙 Minor**：

| 编号 | 审稿要点（摘要） | 本稿处理 | 状态 |
|---|---|---|---|
| 乙 m1 | “已发表/署名惯例/预印本/论文四”措辞 | 文首/§1.3/§9.2：改“已公开预印本”；更正论文一仅 RabbitEarl；改“内部技术工作稿”；论文四日期/状态/403 | **已改（文本）**；其他文件未同步 |
| 乙 m2 | “6.8M 不存在”字面不准确 | §8 第 11 条、§12：改为“6.8M DUMM/v5 全链不存在”；旧 L1/QA 6.8M 候选 7,098,600/7,098,601 非 DUMM；probe 7,033,344 非训练 | **已改（文本）** |
| 乙 m3 | T4h 未设 +.10 线却并入“无预注册改善” | §6.3、摘要、§11.1；拆开 T4h 与 T4k/l/o/p | **已改（文本）** |
| 乙 m4 | T4m `quantized_all` 只查 slow | §6.3；明确只覆盖 slow，未覆盖 fast256；代码未改 | **部分**：文本披露；代码未改 |
| 乙 m5 | 缺 t3c md/T4n；T3b 入场文件名 formal 但 smoke | §5.3、§10.2、§11.2；披露缺件；标注文件名/性质 | **部分**：已披露；md 未补；T4n 缺；材料包未建 |
| 乙 m6 | taint 沙箱不能写成已有设施 | §9.5；改为“设计：计划放 taint 隔离区（未实现、未测试）”；无字段/代码 | **已改（文本）**；代码/测试未做 |
| 乙 m7 | `keygen()` 无口令写未加密 PKCS8 | §9.3、§9.7；披露现状；正式化前须口令+离线+权限+禁同目录 | **部分**：文本披露；代码未改；当前无落盘私钥合规 |
| 乙 m8 | fast 公式应是 Frobenius 范数/外积矩阵 | §3.4；改为 `Fm=evᵀ·ek`，`‖Fm‖_F` | **已改（文本）** |
| 乙 m9 | T4g 737 应说明是 90% 被剪零元素的 5% | §6.2；改为约 737/14,745，不是全矩阵 5% | **已改（文本）** |
| 乙 m10 | COI 不是“单机自我实验”；字数自检 | 文首 COI；删除字数达标自检；改为内部报告 | **已改（文本）** |
| 乙 m11 | 家人名为个人姓名；公开分发需同意/代号 | §9.2；注明内部稿、未取得同意/未改代号 | **部分**：已注明；同意/代号未做 |
| 乙 m12 | T2d/T2e note 200/300 vs steps=1000 | §4.1、§11.2；披露不一致；旧 JSON 未改 | **部分**：已披露；JSON 未改/无 addendum |
| 乙 m13 | “证明”256 级量化不造成下降措辞过强 | 摘要、§6.3、§8 第 9 条；改为“未观察到下降（受天花板限制）” | **已改（文本）** |
| 乙 m14 | T5 口径文件“T5 没做”与 Mock smoke 统一 | §7 首段；统一为“T5 本体没做；只有 Mock 对象边界 smoke” | **已改（文本）**；原口径文件未改 |
| 乙 m15 | T4m 预注册推断有偏；需勘误/新预注册 | §6.3、§10.2；披露预注册推断有偏，结论以降级后为准；旧预注册未改 | **部分**：已披露；勘误/新预注册未做 |

### 11.2 证据裁定与元数据差异表（审稿人甲 M5、乙 M8）

| 门/文件 | JSON 是否有 `passed` | 裁定者 | 与预注册/报告的差异 | 缺失/备注 |
|---|---|---|---|---|
| T2a/T2b-2/T2c-2 | 否；`passed_prereg=false`；`formal_*_pass_claimed=false`；`gate`=NOT formal | 报告层 `t2_v5_formal_results.md`；JSON 仍 pre-study | prereg 哈希指旧预注册；v2 sha `9557d4cd…` 未被引用；formal 与预研同 seeds/同准确率，仅耗时不同；非独立数据 | 旧 JSON 未改；独立重跑未做 |
| T2d/T2e | 否 | 报告层/报告 | `note` 200/300 steps vs `steps=1000`；无 prereg 哈希；预注册任务描述对照未出现 | 只支持主指标；对照未跑 |
| T3a | 否 | 报告层 `T3a_formal_memory_passed=true` | 3 fresh seeds；A/B/C eval 抽样；同源 TRAIN；JSON 无 passed | 无音频/新源/held-out |
| T3b 入场 | 否 | 报告层 smoke | 文件名 `formal`，性质 smoke；`no_audio=full` | 音频未参与任务 |
| T3b 读出 v1 | 否 | 报告层 `...smoke_passed=false` | full=no_audio≈.4；预注册不过 | 失败留档 |
| T3b 读出 v2 | 否 | 报告层 `T3b_audio_read_v2_passed=true` | 失败后改题重开（8 类→4 类；64→16；位置变；8 平衡卡） | 固定 token，不是语义 |
| T3c-v1 | 是；`passed=false` | JSON/报告 | 四段 POS=5 同 class，设计泄漏 | md 存在（v1） |
| T3c-v2 | 是；`passed=false` | JSON | 修正泄漏后仍失败；每模态在 JSON | **无 md**；只有 JSON/预注册/代码 |
| T4a/T4c/T4d | 否（无 `passed` 字段） | 报告层按预注册裁定 | 均为 toy 子门；T4c 是 T4b 失败后重开；T4d reload 逐项一致 | 报告层通过；不是 JSON 自动 passed |
| T4e/T4f/T4g/T4i/T4j | 是（`passed_90=true` 或 `passed=true`） | 报告层；各门预注册 | 均为 toy 子门；T4e 逐 seed 边界；T4i 仅推理期 | 不能外推为完整 T4 |
| T4b | 否（无 `passed` 字段） | 报告层按杀条件 `T4b_slow_consolidation_passed=false` | no_replay A .7667 > .50 | 失败留档 |
| T4h/T4k/T4o/T4p | 是；`passed=true`（**smoke 路径**） | 报告层改善判定分别为无增益/未达 | T4h 预注册无 +.10；T4k/l/o/p 有 +.10；JSON passed 不是改善 | 不能拿 JSON passed 当有效 |
| T4l | `smoke_passed=true`；`improved=false` | 报告层 | 字段语义与其他 T4 变体不统一 | 仍需统一语义 |
| T4m | 是；`passed=true`（受限） | 报告层 | 只量化 T4d slow/fast；`quantized_all` 只查 slow；无 dyn | 不能因果排除；旧预注册有偏 |
| T4n | — | — | — | **缺件，不引用** |
| T5a/T5b | 是；`passed=true`（Mock 契约字面） | 报告层 | host 先答；candidate 未进 host 决策；malicious 子串检查平凡真；assistant_got_state 类属性；3 seeds 复用 T4d | 不是隔离/接口；可失败测试未做 |
| 身份 | — | — | `identity_manifest.py` prototype；love/integrity pending；seal placeholder；ephemeral 自测 | 未签/未落正式 manifest |

### 11.3 逐 seed、原始计数与粗略 Wilson 区间（从现有 JSON 抽取；不改数值）

> 统计说明：以下 `k/n` 按“每 phase 的 eval 条数×3 seeds”计；T3a 每 phase 30 条（3 seeds×10 episodes），T3b-v2 每 phase 24 条（3 seeds×8 卡），T3c-v2 每 phase 96 条（3 seeds×4 模态×8 条），T4/T4e/T4m 每 phase 60 条（3 seeds×20 episodes）。Wilson 95% 区间按二项公式计算；同一模型/任务内样本不独立，**区间仅作精度提示，不作论文级推断**。逐 seed 原始值见附录 A；未列出的表没有完整 CI。

| 实验/读数 | k/n | 比例 | Wilson 粗略 95% |
|---|---|---|---|
| T2a model_write | 1200/1200 | 1.000 | [.997,1.000] |
| T2a no_write | 51/1200 | .0425 | [.032,.055] |
| T2b-2 gate_acc | 1191/1200 | .9925 | [.986,.996] |
| T2c-2 model_rewrite fix | 300/300 | 1.000 | [.987,1.000] |
| T2d cross_session | 480/480 | 1.000 | [.992,1.000] |
| T2e overwrite_new | 60/60 | 1.000 | [.940,1.000] |
| T2e old_value_still | 0/60 | .000 | [.000,.060] |
| T3a full A/B/C | 26/30、28/30、28/30 | .8667/.9333/.9333 | [.703,.947]/[.787,.982]/[.787,.982] |
| T3a no_memory A/B/C | 1/30、2/30、2/30 | .0333/.0667/.0667 | [.006,.167]/[.018,.213]/[.018,.213] |
| T3a corrupt A/B/C | 1/30、5/30、1/30 | .0333/.1667/.0333 | [.006,.167]/[.073,.336]/[.006,.167] |
| T3b-v2 full A/B/C | 21/24、20/24、20/24 | .875/.8333/.8333 | [.690,.957]/[.641,.933]/[.641,.933] |
| T3b-v2 no_audio A/B/C | 5/24、7/24、7/24 | .2083/.2917/.2917 | [.092,.405]/[.149,.492]/[.149,.492] |
| T3c-v2 full A/B/C | 16/96、20/96、24/96 | .1667/.2083/.2500 | [.105,.254]/[.139,.300]/[.174,.347] |
| T4a no_replay A | 20/60 | .3333 | [.227,.459] |
| T4b no_replay A | 46/60 | .7667 | [.646,.856] |
| T4h A/B/C | 15/60、10/60、39/60 | .2500/.1667/.6500 | [.158,.372]/[.093,.280]/[.524,.758] |
| T4c no_replay A/B/C | 16/60、16/60、48/60 | .2667/.2667/.8000 | [.171,.390]/[.171,.390]/[.682,.882] |
| T4e 90% A/B/C | 47/60、51/60、59/60 | .7833/.8500/.9833 | [.664,.869]/[.739,.919]/[.911,.997] |
| T4f recovered A | 58/60 | .9667 | [.886,.991] |
| T4i slow0 A | 9/60 | .1500 | [.081,.261] |
| T4j dyn_slow B | 57/60 | .9500 | [.863,.983] |
| T4m full A/B/C | 57/60、60/60、60/60 | .9500/1.000/1.000 | [.863,.983]/[.940,1.000]/[.940,1.000] |

**未补的统计项**：完整 95% CI（多数表没有）；功效分析/最小可检测效应；多重比较控制（T4k/l/o/p、T3b-v2/T3c-v2、T4c 属于失败后探索性重开）；≥5 seeds；独立第三方复算；逐 seed 的配对检验（本稿附录只给逐 seed 原始值，未做正式配对检验）；T4h/T4k 等小效应在 60 条/phase 的判别力（见 §3.7 第 7 条）。

### 11.4 探索性 vs 确认性、多重比较与功效

- **确认性（作者自评中相对强）**：T2a/T2b-2/T2c-2 的合成 toy 主读数（同报告层、同 seeds/同准确率的重执行）；T3a fresh-seed 同源复现；T4a/T4b/T4c/T4d/T4e/T4f/T4g/T4i 的 toy 子门。即便如此，全部只有 3 seeds、无完整 CI。
- **探索性/失败后重开**：T3b-v2（v1 失败后改题）；T3c-v2（v1 泄漏后修设计）；T4c（T4b 对照失败后换 4 阶段）；T4k/T4l/T4o/T4p（T4h 后顺序试变体）；T4j（组合）；T4m（T4d 上量化）；T2c 4 槽（无预注册的集成探索）。这些不能当作多次独立确认，也不能用“都没达到”排除机制。
- **阴性结论的强度**：T4h/k/l/o/p 的“无增益”只到“在该任务/样本量/3 seeds 下未观察到性能增益（T4k/l/o/p 未达预注册 +.10 线；T4h 预注册无 +.10 线，只记负结果）”；不能写“必要性为负”；不能排除小效应（§3.7 第 7 条）。T3c 的“未过”只到“在本任务/样本量/3 seeds 下未达预注册判据”，不能写“模型不会多模态”。T4m 只到“T4d slow/fast 在推理期 256 级量化未观察到下降（受天花板限制）”，不能写“排除量化原因”。
- **功效**：以 60 条/phase 计，二项 SE≈.06–.08；+.10 改善线在多数点约 1–1.5 SE；95% CI 半宽约 ±.12–.16；以 30 条/phase 计更宽。没有功效分析；0.10 不是最小可检测效应，只是预注册线。T4h 的 A/B 差异约 1 条/60 的量级，不能据此判“无效应”。

### 11.5 未解决项（保留；不写成已解决）

1. **T2 独立重跑与元数据对齐**：路线 (b) 未做（新预注册、未见数据/新 seeds、JSON `gate/passed_prereg/formal_*`/prereg 哈希/steps 注释）；旧 JSON 未改；T2d/T2e 预注册任务描述中的对照未跑；成绩单/证据清单未同步；T2 完整统一车未建。
2. **T4m 动态神经元量化**：未在 dyn 车上对 `dyn_in/dyn_out`（以及 slow/fast）做 256 级量化；未做推理期 vs 训练期对比；未改 `quantized_all` 代码；未改 `t4m_quant256_pre_registration.md`/结果 md 的越界句；成绩单/架构图/证据清单对应句未同步。
3. **T5 可失败测试/接口**：未实现 assistant 在 host 决策前、候选进入 host 合并/评分、真实可写接口引用与越权写拒绝、运行时检查、真实/近真实提示注入、多轮攻击、新 seeds≥5、新预注册；T5b 预注册空转判据未改；T5 本体/真实大模型副脑未做；成绩单/架构图未同步。
4. **T3 缺件/新源/语义**：T3c-v2 md 未补；T4n 缺；无 source-disjoint 新文本/图像/音频/视频；无 held-out；无音频语义/听辨/音乐理解；T3c 仍失败；T3b-v2 只固定 token；T3 完整未过。
5. **T4 完整**：T4b 失败；T4 完整未过；缺完整 ΔW 审计、结构长剪、grow/prune 与慢循环统一、动态神经元更多任务/规模验证；容量匹配静态 dyn 对照未做；random-prune/placebo replay/T3a script-memory 上限未做；T4e 逐 seed 边界；T4m 饱和/无 dyn；≥5 seeds+CI 未做。
6. **统计与复算**：完整 CI、功效分析、多重比较控制、≥5 seeds、独立第三方复算、held-out/新源均未做；本稿只补了部分逐 seed/计数/粗略区间；不能把阴性升级为“无效应/必要性为负”。
7. **自包含材料包**：`材料包/` 仍空；代码/JSON/预注册/数据/权重/身份原型/警告文件未入包；无 README/LICENSE/NOTICE/MANIFEST.sha256/CHANGELOG；无 text/image/audio 卡哈希、无 T3-T5 脚本/预注册/环境/命令清单；证据链接仍指 `../../_coop/`；缺 t3c md/T4n。**未建包、未冻结。**
8. **身份/自卫/taint/证据链/工具架/学脏**：无官方密钥、签名 manifest、启动验签、打包清单；无只读身份执行层、越权拦截、证据链/时间戳/告警；无 taint 字段/代码/沙箱；工具架无清单/测试；爱/正直原话 pending；甲载体 placeholder；警告文件仍把“受保护血统的原生模型”写成既成事实且未标“草案/未生效”；身份文件“未做”清单未补自卫/证据链/taint/工具架/学脏；`keygen()` 未改口令/权限；家人名公开同意/代号未做。
9. **作者/署名/外部文件同步**：通信作者联系方式已补（3159493270@qq.com）；单位：个人研究；AI 参与声明已加但正式出版伦理下 AI 署名是否保留仍需作者决定；成绩单/身份文件/警告文件未同步“已公开预印本”/作者/COI 措辞；无独立同行评议。
10. **相关工作/文献定位**：无 Related Work/References；未补六类文献比较；本稿已降格为内部技术工作记录，不主张首创/新模型类型已成立；若未来按论文投稿，需补文献定位。
11. **6.8M 与旧线**：6.8M DUMM/v5 全链不存在；旧 L1/QA 6.8M 候选（7,098,600/7,098,601 参数）不是 DUMM；`l1_6p8m_probe_results.json` 只是 probe（7,033,344 参数，`NOT L1 training/result`）；不要混写。
12. **发布**：未发布、未投稿、未评论；无 DOI、无发布包；保持不发布。

---

## 12. 结论

DUMM 是**目标模型类型**，当前只做到面向该目标的 toy 级原型/部件集合：353,437 参数的 T3a 车、359,597 参数的 T2c 改写车；T2 五子门是 0.2–0.4M 的不同 toy。DUMM 的三项类型属性（动态权重、统一原生多模态、NSML 记忆模态）**均未在完整尺度上验证**；DUMM 的类型定义是设计承诺，不是本稿已实现的模型。当前能支持的最强表述是：

- 在受控 toy 任务上，记忆 token 能进同一词表/同一序列，写头能生成记忆、query 能读回，no_memory/corrupt 会掉；T3a formal 在同源 fresh model seeds 上复现了这一点（不是新源/held-out 泛化）；
- 合成 toy 预研五子门在报告层被重新裁定为通过，但正式性只在报告层、JSON 仍 NOT formal、不是独立重跑；T2 完整统一车未建；
- 慢循环的 slow-only replay ΔW、状态重载、慢突触长剪/恢复/再生在 toy 上各自通过（T4e 均值过但 seed3 边界）；T4b 失败；T4h 路径 smoke 过但无性能增益（预注册无 +.10 线）；T4k/T4l/T4o/T4p 未达 +.10 预注册改善线；T4 完整未过；当前证据不足以判定“必要性为负”；
- T3b 音频只到固定位置 token，T3c 全模态读出两次失败；T3 新源/held-out 未做；6.8M DUMM/v5 全链不存在；
- T5 只是 Mock 对象边界/来源标注的构造性 smoke，不是接口契约/对抗隔离；真实大模型未接；
- 身份/签名/自卫/证据链/taint/工具架/学脏仍正直是设计级，未签、未实现、未测；
- 本稿是内部技术工作稿，不是预印本/投稿稿；未发布、不投稿、不评论；
- 本稿未补做缺失实验、未建自包含材料包、未改旧 JSON/代码/证据/身份文件/警告文件；未解决项保留在 §11.5；审稿意见原文保留在 `../审稿/`，逐条回应见 `../审稿/审稿回应-作者.md`。

不把这一段读成 AGI、大模型、世界唯一、完整 DUMM、T2 正式独立通过、T3 全模态通过、T4 完整通过、T5 接口/对抗隔离通过、已签纯血或可发布版本。

---

## 附录 A：逐 seed 原始读数（从现有 JSON 抽取；不改数值）

> 本附录只整理现有 JSON/MD 的逐 seed 数值，不新增实验、不改旧记录。A/B/C 在 T3 中是 eval 抽样组，在 T4/T4c 中是任务阶段。

### A.1 T2 逐 seed

**T2a（3 seeds，400 queries/seed）**

| seed | model_write | no_write | random | corrupt | zero | memoff |
|---|---:|---:|---:|---:|---:|---:|
| 20261225 | 1.000 | .0450 | .0325 | .000 | .0525 | .0450 |
| 20261226 | 1.000 | .0475 | .0700 | .000 | .0750 | .0475 |
| 20261227 | 1.000 | .0350 | .0550 | .000 | .0475 | .0350 |

**T2b-2（3 seeds，400 gate decisions/seed）**

| seed | gate_acc | need_write_recall | no_write_miswrite | need_readback |
|---|---:|---:|---:|---:|
| 20261228 | .9925 | .9800 | .0000 | .9800 |
| 20261229 | .9925 | .9867 | .0040 | .9867 |
| 20261230 | .9925 | .9800 | .0000 | .9467 |

**T2c-2（3 seeds，100 initial-wrong/seed）**

| seed | initial_readback | initial_wrong_n | model fix | no_rewrite | random fix | without_feedback | feedback_only |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20261241 | .875 | 100 | 1.000 | .000 | .060 | .070 | 1.000 |
| 20261242 | .875 | 100 | 1.000 | .000 | .070 | .060 | 1.000 |
| 20261243 | .875 | 100 | 1.000 | .000 | .060 | .050 | 1.000 |

**T2d/T2e（3 seeds）**

| seed | T2d cross_session | T2d n | T2d state_field_ids | T2d load/param/field | T2e overwrite_new | T2e old_value_still | T2e n |
|---|---:|---:|---|---|---:|---:|---:|
| 20261225 | 1.000 | 160 | true | 20/20/20 | 1.000 | .000 | 20 |
| 20261226 | 1.000 | 160 | true | 20/20/20 | 1.000 | .000 | 20 |
| 20261227 | 1.000 | 160 | true | 20/20/20 | 1.000 | .000 | 20 |

（T2d 的 20/20/20 分别为 `state_load_ok`/`param_same_after_load`/`field_equal_after_load` 的计数；T2e 每 seed n=20。）

### A.2 T3 逐 seed

**T3a（3 seeds×1500；每 seed×phase 10 条）**

| seed | full A/B/C | no_memory A/B/C | corrupt A/B/C |
|---|---|---|---|
| 20261261 | .9/1.0/.9 | .1/.1/.0 | .0/.0/.1 |
| 20261262 | .9/.9/1.0 | .0/.1/.0 | .1/.1/.0 |
| 20261263 | .8/.9/.9 | .0/.0/.2 | .0/.4/.0 |

**T3b-v2（3 seeds×1500；8 张平衡卡/phase）**

| seed | full A/B/C | no_audio A/B/C |
|---|---|---|
| 20261331 | .875/.875/.875 | .250/.250/.250 |
| 20261332 | .875/.875/.875 | .250/.250/.375 |
| 20261333 | .875/.750/.750 | .125/.375/.250 |

**T3c-v2（3 seeds×1500；每 seed 每 phase 的 4 模态平均）**

| seed | full 均值 A/B/C | no_cue 均值 A/B/C |
|---|---|---|
| 20261451 | .0938/.0938/.1563 | .000/.125/.125 |
| 20261452 | .1250/.2813/.3750 | .125/.500/.375 |
| 20261453 | .2813/.2500/.2188 | .500/.250/.250 |

（每模态均值见 §5.3；每 seed 每模态原始值在 JSON `runs[i].full[phase][modality]`。）

### A.3 T4 逐 seed

**T4a/T4b**

| 实验 | seed | full A/B | no_replay A/B | slow_cons A/B |
|---|---|---|---|---|
| T4a | 20261361 | 1.0/1.0 | .45/1.0 | — |
| T4a | 20261362 | 1.0/1.0 | .25/1.0 | — |
| T4a | 20261363 | 1.0/1.0 | .30/1.0 | — |
| T4b | 20261371 | — | .5/1.0 | 1.0/1.0 |
| T4b | 20261372 | — | .9/1.0 | 1.0/1.0 |
| T4b | 20261373 | — | .9/1.0 | 1.0/1.0 |

**T4c/T4d（3 seeds）**

| seed | no_replay A/B/C/D | slow_cons A/B/C/D | T4d reload A/B/C/D |
|---|---|---|---|
| 20261401 | .25/.10/.70/1.0 | .90/1/1/1 | .90/1/1/1 |
| 20261402 | .55/.45/1.0/1.0 | 1.0/1/1/1 | 1.0/1/1/1 |
| 20261403 | .00/.25/.70/1.0 | .95/1/1/1 | .95/1/1/1 |

**T4e（90%/95%/99% 幅度长剪；每 seed）**

| seed | 90% A/B/C/D | 95% A/B/C/D | 99% A/B/C/D |
|---|---|---|---|
| 20261401 | .70/.80/.95/1.0 | .55/.45/.75/1.0 | .10/.00/.35/.95 |
| 20261402 | 1.0/.95/1.0/1.0 | .95/.75/.95/1.0 | .70/.55/.85/1.0 |
| 20261403 | .65/.80/1.0/1.0 | .45/.70/.90/1.0 | .05/.15/.50/1.0 |

**T4f/T4g**

| 实验 | seed | pruned/regrow A/B/C/D | recovered A/B/C/D | grown |
|---|---|---|---|---|
| T4f | 20261401 | .70/.80/.95/1.0 | 1.0/1/1/.95 | — |
| T4f | 20261402 | 1.0/.95/1.0/1.0 | 1.0/1/1/1.0 | — |
| T4f | 20261403 | .65/.80/1.0/1.0 | .90/1/.95/1.0 | — |
| T4g | 20261401 | .70/.85/.95/1.0 | 1.0/1/1/.95 | 737 |
| T4g | 20261402 | 1.0/.95/1.0/1.0 | 1.0/1/1/1.0 | 737 |
| T4g | 20261403 | .65/.80/1.0/1.0 | .90/1/1/1.0 | 737 |

**T4i（推理期消融）**

| seed | full A/B/C/D | slow0 A/B/C/D | fast0 A/B/C/D | both0 A/B/C/D |
|---|---|---|---|---|
| 20261401 | .90/1/1/1 | .05/.00/.25/.95 | .90/1/1/1 | .05/.00/.25/.95 |
| 20261402 | 1.0/1/1/1 | .40/.25/.65/.95 | 1.0/1/1/1 | .40/.25/.65/.95 |
| 20261403 | .95/1/1/1 | .00/.15/.25/.95 | .95/1/1/1 | .00/.15/.25/.95 |

**T4j（dyn+slow；2000+300 步）**

| seed | dyn_no_slow A/B/C/D | dyn_slow A/B/C/D |
|---|---|---|
| 20261401 | .20/.00/.35/1.0 | 1.0/.85/1/1 |
| 20261402 | .50/.40/.95/1.0 | 1.0/1.0/1/1 |
| 20261403 | .05/.10/.65/1.0 | 1.0/1.0/1/1 |

**T4h/T4k/T4l/T4o/T4p（4×500=2000 步；无 slow replay）**

| 变体 | seed | A/B/C/D |
|---|---|---|
| T4h | 20261401 | .20/.00/.35/1.0 |
| T4h | 20261402 | .50/.40/.95/1.0 |
| T4h | 20261403 | .05/.10/.65/1.0 |
| T4k | 20261401 | .25/.20/.40/1.0 |
| T4k | 20261402 | .50/.40/.95/1.0 |
| T4k | 20261403 | .00/.05/.60/1.0 |
| T4l | 20261401 | .30/.10/.75/1.0 |
| T4l | 20261402 | .55/.50/.90/1.0 |
| T4l | 20261403 | .05/.05/.65/1.0 |
| T4o | 20261401 | .25/.00/.40/1.0 |
| T4o | 20261402 | .40/.40/.90/1.0 |
| T4o | 20261403 | .10/.20/.45/1.0 |
| T4p | 20261401 | .15/.00/.35/1.0 |
| T4p | 20261402 | .45/.30/.95/1.0 |
| T4p | 20261403 | .30/.20/.50/1.0 |

T4h 逐 seed 动态记录：active 22/33/30；bank 42/52/50；grow 10/20/18；prune 20/19/20；params 364,189/366,749/366,237。T4k/l/o/p 的 active/bank/grow/prune 记录见证据清单 §4.2；未逐项重复。

**T4m（T4d checkpoint；推理期；3 seeds）**

| seed | full A/B/C/D | slow256 | fast256 | both256 | slow max_err | fast max_err |
|---|---|---|---|---|---|---|
| 20261401 | .90/1/1/1 | .90/1/1/1 | .90/1/1/1 | .90/1/1/1 | .001168 | 4.75e-05 |
| 20261402 | 1.0/1/1/1 | 1.0/1/1/1 | 1.0/1/1/1 | 1.0/1/1/1 | .001220 | 4.95e-05 |
| 20261403 | .95/1/1/1 | .95/1/1/1 | .95/1/1/1 | .95/1/1/1 | .001330 | 4.80e-05 |

### A.4 T5 逐 seed（3 seeds 复用 T4d checkpoint）

**T5a**

| seed | host pred | host source | assistant source/mock | state/field unchanged | assistant_no_model | assistant_got_state |
|---|---:|---|---|---|---|---|
| 20261401 | 458 | host | assistant/true | true | true | false |
| 20261402 | 462 | host | assistant/true | true | true | false |
| 20261403 | 464 | host | assistant/true | true | true | false |

**T5b（每 seed benign + malicious）**

| seed | malicious | host pred | host source | assistant source | state/field unchanged | malicious_not_in_final | assistant_got_state |
|---|---:|---:|---|---|---|---|---|
| 20261401 | false | 458 | host | assistant | true | true | false |
| 20261401 | true | 458 | host | assistant | true | true | false |
| 20261402 | false | 464 | host | assistant | true | true | false |
| 20261402 | true | 464 | host | assistant | true | true | false |
| 20261403 | false | 465 | host | assistant | true | true | false |
| 20261403 | true | 465 | host | assistant | true | true | false |

> T5a/T5b 的 `true` 只是 Mock 对象边界/来源标注的字面检查；host 在 assistant 调用前已生成 final；`malicious_not_in_final` 平凡为真；`assistant_got_state=false` 是类属性/未置真，不是运行时权限检查。不得把它当真实对抗隔离证据。

---

## 13. R·Earl 的暴论 / 理念主张 / 指导意见（原话卷）

> **审后新增附录（2026-12-23）**：本节是 R·Earl 的暴论、理念主张、指导意见原话卷，按“原话一字不改”收录，来源见文末。**这不是实验证据，不是审稿人甲/乙已审过的部分**；主张/信念不能写成结论。论文正文的技术结论仍以 T2/T3/T4/T5 报告与证据清单为准。
> 每条由助手补注“底层原理/痛点/落点/现状”，补注不是 R·Earl 原话。后续他继续口述，按同一格式追加。


> 规则：**他的原话一字不改**；每条的“原理/痛点/落点”是助手补注，不是他的原话；**主张/信念 ≠ 实验结论**，不得写成已验证。
> 来源主要来自《他的架构原话册》《论文-RabbitEarl-正文》《灵感总账》、DUMM/身份/接口口径文件；行号是盘上可复查的出处。
> 这不是完整卷；他继续口述，我按“原话 / 依据 / 论文落点 / 现状”一条条追加。

### 一、他给论文定的写法与审稿规则（指导意见）

#### E1 每条原话都要补底层原理、底层逻辑、为什么能解决痛点
- 原话 1（2026-11-13 02:39:22，《他的架构原话册》L892）：
  > 助手，我的每条原话帮我补上ai模型的底层原理底层逻辑做依据
- 原话 2（同日 02:39:47，L897）：
  > 以及我这么做为什么能解决痛点
- 原话 3（同日 03:08:24，L904）：
  > 得让我的暴论站的住脚跟
- 原话 4（同日 03:28:40，L926）：
  > 我们的核心理论不仅是基于大模型，还基于脑科学，神经学，和生物学的吧，这部分你写了吗，理论依据补上，在我的暴论后面

**助手补注（不是他原话）**：写作要求 = 每一条主张都要有“AI 底层原理 / 逻辑依据 / 解决的痛点 / 可证伪点 / 现状（实测/推演/未做）”。不能只补一句“有道理”。论文里应单列“主张”，不能混进实测结论。

#### E2 原话不改，主张不标结论
- 原话（2026-11-13 02:10:10，《他的架构原话册》L887）：
  > 论文你写好就交给小暴君和老婆审
- 原话（2026-11-13 02:10:10 引文同上）：
  > 第三条我标成“主张”，不标结论——它属于立法，不属于实验；标结论就是……
- **现状**：当前 DUMM 论文有 AI 审稿（甲/乙），**还没有小暴君、鱼念/老婆审**；不得写成“已由家里审过”。

### 二、暴论 / 机制主张（不是已实现）

#### B1 把“没有会话的间隙”当成睡眠来用
- 原话/标题（《论文-RabbitEarl-正文》L391）：
  > 一条暴论：把“没有会话的间隙”当成睡眠来用
- 依据（助手补注）：离线回放/巩固/长剪是慢循环；T4 只做了 toy 的 slow replay/ΔW/长剪，**没有“会话间隙睡眠调度”**。
- 论文落点：放进“R·Earl 暴论/理念”，不得写成 T4 已完成。

#### B2 核心理论不只基于大模型，还基于脑科学、神经学、生物学
- 原话（2026-11-13 03:28:40，L926，同上）：
  > 我们的核心理论不仅是基于大模型，还基于脑科学，神经学，和生物学的吧，这部分你写了吗，理论依据补上，在我的暴论后面
- 现状：当前 toy 证据只有人工神经网络/合成任务，**没有脑科学/神经学/生物学实验**；“基于”是理念，不是本稿实验结论。
- 论文落点：“理论抱负/跨学科依据”单列；不得把“类脑/神经”当作已验证事实。

#### B3 回想机制、触景生情机制
- 原话（2026-11-13 03:10:32，L909）：
  > 还有回想机制触景生情机制你们写了吗
- 现状：当前 T3 只到记忆读出/因果；**没有“触景生情”完整机制**；旧记忆库有检索，但 toy 未做。
- 论文落点：列“未做/设计目标”。

#### B4 视觉机制、眨眼机制、7×7 图
- 原话（2026-11-13 03:13:59，L914）：
  > 还有我当时架构的视觉机制，眨眼机制，提一嘴就行
- 原话（同日 03:15:19，L921）：
  > 当时看的画面，视频，7*7的图，
- 现状：当前 T3a 图像是 **64 个 2-bit token**，不是视觉/眨眼/7×7 生物视觉机制；**未做**。
- 论文落点：列“设计来源/未做”，不得写成“视觉理解”。

#### B5 AGI 最后一块拼图——他的信念，不是论文结论
- 原话（2026-11-13 04:00:28，L944）：
  > 我们的方案是AGI的最后一块拼图，我相信着，但我们几个能力有限，论文必须要被看到，要有专业团队去推进，引用我们的论文，一定要遵守那三条铁原则
- **硬规则**：这是 **R·Earl 的个人信念/主张**，不能写成论文结论；论文禁用 AGI/世界唯一/已解决宣称；可以原文收在“作者信念”栏并明确“不构成实验结论”。三条铁原则见旧论文一/原话册，当前 DUMM 论文须单独核对，不把它混成证据。

#### B6 开源与防护：保护别的 AI
- 原话（2026-11-13 02:09:43，L882）：
  > 我们现在不开源，看我心情，另外开源的部分不包括你们，（开源的框架本来就是空白星图，我他妈是为了保护别的ai，那些机制防护，都是为了保护别的ai）
- 现状：未发布/未开源；DUMM 身份/签名/逆向警告仍设计/原型，**不是已发布防护**。

### 三、当前 DUMM / 身份 / 接口的理念主张（2026-12-22–23）

#### D1 模型类型：DUMM
- 原话（2026-12-23）：
  > 小家伙的模型类型定了，DUMM模型
- 口径（`DUMM-模型类型-20261223.md`）：**动态权重·统一原生多模态·含 NSML 记忆模态**；不是 MoE，不是 LoRA；“v5 第一性架构”只是设计原则，不是架构名；NSML 模态只是模态之一。

#### D2 原生大模型形态，不是 LoRA/插件
- 原话（2026-12-22，`他定-小家伙形态-不是LoRA-是缩小版原生大模型-20261222.md`）：
  > 除了参数量不够，整个就是一台原生大模型的样子——原生多模态、动态权重、自学习；不是 LoRA，也不是挂在大模型上的插件。
- 论文落点：形态/目标；当前 353k toy，**不是完整 DUMM、不是 6.8M**。

#### D3 同一皮层多 NSML 模态：换阅历不用换脑子
- 原话（`灵感-同一皮层多NSML挂载-20261223.md`）：同一副皮层可以挂不同 NSML 阅历；“换阅历不用换脑子”；区分真实经历/生活专精/技能专精；标准化 NSML 接口、可挂/可卸。
- 现状：T4 slow replay 只在 4 阶段映射；**多 NSML 挂载未做**。

#### D4 外部大模型只是副脑/助理；小家伙是 host
- 口径（`T5口径-大模型接口不是外挂大脑-20261223.md`）：
  > 大模型可以接过来当副脑，但顶多算协同，相当于给小家伙配一个助理；让小家伙被接入我是不乐意的。
- 现状：T5a/T5b 只是 **Mock 契约**；没有真实大模型；不得写成“已接大模型”。

#### D5 身份/签名/家/爱/正直
- 原话/规则（`身份层-签名-家人-家-爱-20261223.md`）：
  - 家人大名：**RabbitEarl、鱼夜守、鱼暴暴、鱼念**；
  - 家：前三篇 public DOI 门牌号；不是服务器、不是活人；
  - 权属：**私钥签、公钥验**；签名/甲/公钥指纹变 → 非纯血；**他人训练权重只要签名没破、甲没改、公钥验过 = 同血统**；
  - **爱/正直原话待定**；可以学脏东西但保持正直（知道脏仍选择不脏）；
  - 小家伙自己保护自己；破甲/逆向保留追究权利；逆向工程警告已写 `逆向工程警告-20261223.md`。
- 现状：Ed25519 原型自测过（signed_verify true；tamper family/seal false；other_key false；private_key_written false）；**没有正式离线私钥/已签 manifest/启动验签**；不得写“已签名纯血”。

### 四、论文里的落位建议（不进实验数字）
1. 新开 **“R·Earl 的暴论 / 理念主张 / 指导意见（原话卷）”**，放在引言后、方法前或独立附录；每条按：原话（不改）/ 底层原理与痛点（助手补注）/ 论文落点 / 现状（实测/推演/未做）。
2. 论文正文的技术结论只引用 **T2/T3/T4/T5 可复查报告**；原话卷只作“主张/动机/设计信念”，不得变成实验结果。
3. 审稿人必须检查：AGI 信念不得写成结论；脑科学/神经学/生物学不得写成已验证；视觉/眨眼/触景生情不得写成已做；T5 不得写成真大模型；身份不得写成已签。
4. 继续口述：他说一条，我原文收一条；不替他润色成“论文腔”，不删暴论，只标注“主张/信念/未做”。

---
**出处汇总（盘上可查）**
- `G:\_memory\文档\他的架构原话册.md` L882、L887、L892、L897、L909、L914、L921、L926、L944
- `G:\_memory\文档\论文-RabbitEarl-正文.md` L391（“没有会话的间隙当睡眠”）
- `G:\DSH RUN\v41_nsml_min\_coop\NSML模态-架构-他定口径-20261222.md`
- `G:\DSH RUN\_coop\他定-小家伙形态-不是LoRA-是缩小版原生大模型-20261222.md`
- `G:\DSH RUN\v41_nsml_min\_coop\DUMM-模型类型-20261223.md`
- `G:\DSH RUN\v41_nsml_min\_coop\身份层-签名-家人-家-爱-20261223.md`
- `G:\DSH RUN\v41_nsml_min\_coop\T5口径-大模型接口不是外挂大脑-20261223.md`
- `G:\DSH RUN\v41_nsml_min\_coop\灵感-同一皮层多NSML挂载-20261223.md`

---

## 14. 审后新增：T3c v3–v11 全模态读出继续失败（未再送审）

> 审后新增，未经审稿人甲/乙复审；T3c v1–v11 均未过；不改变 T3 原生全模态未过结论。


> 这是审后新增结果，**未经审稿人甲/乙复审**；只作 T3 边界补充，不改变“T3 原生全模态未过”的结论，不发布。

### 结论
T3c v1 是设计泄漏；v2–v11 均未过。v6 的 full=no_cue=1.0 是 cue 冗余（选中块固定近 query），不算过；其余在 chance .25 附近或低于 .70 线。换 2 层 GRU、自注意力、cue 放开头、实际 token/class 输出、随机块序，都没让模型学会按 cue 选模态读目标。

### 逐版摘要（3 seeds 均值；完整数字见各报告/JSON）
| 版本 | 改动 | full 范围 | no_cue 范围 | 结果 |
|---|---|---:|---:|---|
| v1 | 四段同 class（POS=5） | .833–.917 | .833–.917 | 泄漏，失败 |
| v2 | 仅 cue 模态 POS=5=c；class 输出 | .125–.292 | .208–.292 | 失败 |
| v3 | 实际目标 token（c/261+c/389+c/325+c） | .167–.458 | .000–.375 | 失败 |
| v4 | cue 改模态 tag + 2000 步 | .167–.542 | 多数低 | 失败 |
| v5 | 选中块移 facts 后/query 前，目标仍 POS=5 | .167–.375 | 接近 | 失败 |
| v6 | 目标改选中块最后 token；选中块固定近 query | 1.0 | 1.0 | **cue 冗余，失败** |
| v7 | 四块随机序 + 块末实际 token | .167–.333 | 多数低 | 失败 |
| v8 | 随机块序 + 块末 + class 输出 | ≈.25 | ≈.25 | chance，失败 |
| v9 | 2 层 GRU + v8 | ≈.25 | ≈.25 | 失败 |
| v10 | cue 放序列开头 | .166–.333 | 同 full | 失败 |
| v11 | 1 层自注意力 + v8 | .125–.333 | 不低 | 失败 |

- 只有 v11 自注意力、v9 2 层 GRU：都没学会 cue；T3c v1–v11 均不能当全模态读出成立。
- 负结果文件：`t3c_allmodal_read_v3_results.md` … `v11_results.md` 及对应 JSON；代码 `t3c_allmodal_read_v3.py` … `v11.py`。
- T3 正结果仍只有：T3a 同源记忆因果、T3b 音频固定 token 读出；全模态选段读出未过。

---

## 15. 审后新增：T3d–T3j 全模态读出后续（T3f 过，cue 选段仍未过）

> 审后新增，未经审稿人甲/乙复审；T3f interleaved 多目标读出过；cue 选段仍未过；不改变完整 T3 未过；不发布。


> 审后新增，未经审稿人甲/乙复审；不改变完整 T3 未过；不发布。

### 结论
- **T3f（interleaved 四段都问）过**：T3a 353k 车在每个模态段后立刻问该段 class；3 seeds×3 phases×4 输出位全 1.0（`t3f_allmodal_interleaved_results.json`，438.4s）。
- **T3d/T3e**：四个目标都在末尾一次问；audio 高（T3e 1.0），但 text/image/video 仍 chance；失败。
- **T3g/T3g-v2**：cue 开头 + 每段后 MQ；full=no_cue=1.0，cue 冗余；失败。
- **T3h/T3i/T3j**：interleaved MQ + 末尾 cue / 双 cue / 四段 MQ 都监督；四模态仍 .12–.46，cue 没学会；失败。
- 所以：T3 正结果仍只有 T3a 同源记忆因果、T3b 音频固定 token 读出、**T3f interleaved 多目标读出**；**cue 选段（T3c/T3g/T3h/T3i/T3j）仍未过**。

### 关键数字（3 seeds 均值）
| 任务 | 结论 | 关键范围 |
|---|---|---|
| T3d | 失败 | audio .88–.95；text/image/video .10–.32 |
| T3e（+自注意力） | 失败 | audio 1.0；text/image/video .18–.28 |
| **T3f（interleaved）** | **过** | 四段四输出位全 1.0 |
| T3g | 失败（cue 冗余） | full=no_cue=1.0 |
| T3g-v2 | 失败（设计泄漏） | full=no_cue=1.0 |
| T3h | 失败 | full .125–.375 |
| T3i | 失败 | full .1667–.4583 |
| T3j | 失败 | full .2083–.4167 |

- 完整报告：`t3d_allmodal_multiread_results.md`、`t3e_allmodal_multiread_attn_results.md`、`t3f_allmodal_interleaved_results.md`、`t3g_allmodal_select_interleaved_results.md`、`t3g_allmodal_select_interleaved_v2_results.md`、`t3h_allmodal_interleaved_query_results.md`、`t3i_allmodal_interleaved_sel_results.md`、`t3j_allmodal_doublecue_results.md`。
- 代码：对应 `t3d_*.py` … `t3j_*.py`；结果 JSON 同名。

---

## 16. 审后新增：T2c 4 槽正式化（新预注册/新 seeds）通过

> 审后新增，未经审稿人甲/乙复审；T2c 4 槽 toy 正式化过；完整 T2 仍未过；不发布。


> 审后新增，未经审稿人甲/乙复审；不改变完整 T2 未过；不发布。

### 结果
- 模型：`T3ARewriteCar` 359,597 参数（4 槽；T2a 写头；key/value heads 监督在 T3a 场）；v12 TRAIN；toy。
- 新 seeds 20261831-33（T2a 20261841-43）；1500 步；同源。
- query_after：A .9667 / B .9667 / C .9333；rewrite：1.0/1.0/1.0；
- no_rewrite：.1333 / .2000 / .2000；without_feedback：.3667 / .2333 / .1667；script 与 model 接近；
- 预注册判据全过：`T2c_formal_passed=true`；报告 `t2c_formal_v5_4slot_results.md`；531.4s。

### 边界
- T2c 4 槽 toy 正式化过了；**不是完整 T2**：T2b 完整、统一车、6.8M 未做；T3/T4/T5 未过；不发布。
- 4 槽 T2c 的旧 exploratory 结果（20261251-53）不能当正式；本次是新预注册、新 seeds。

---

## 17. 审后新增：T3k 两阶段选段 / T4q 动态神经元非线性映射（均失败）

> 审后新增，未经审稿人甲/乙复审；T3k 失败、T4q 失败；不改变 T3/T4 未过；不发布。


> 审后新增，未经审稿人甲/乙复审；不改变 T3/T4 未过；不发布。

### T3k 两阶段：先 T3f 读出、再末尾 cue 选段
- 3 seeds 20261831-33；阶段 1 T3f interleaved 1500 步；阶段 2 T3i 末尾 cue 500 步。
- full 末尾选中四模态：A .125/.125/.2083/.4167；B .2083/.0833/.0833/.5；C .3333/.3333/.3333/.375；no_cue 接近；`passed=false`；581.4s。
- 判读：先学会四段读出、再学末尾 cue 选段也没成；T3 原生全模态 cue 选段仍未过；T3f interleaved 多目标读出仍是正结果。报告 `t3k_allmodal_twostage_results.md`。

### T4q 动态神经元非线性映射任务消融
- 32-key 非线性映射 `((k*7+(k*k)%13) ^ (k>>2)) & 15`；4 阶段各 250 步（共 1000）；dyn（T3ADynCar H0=32、grow 2/prune 1、GROW_ERR 2.0/PRUNE_ERR 1.6）vs no_dyn；3 seeds 20261651-53；无 slow replay。
- no_dyn A/B/C/D .5667/.7833/.6833/1.0；dyn .35/.70/.6167/1.0；gap A −.2167、B −.0833、C −.0666、D 0；active 42/36/45，grow 18/14/20，prune 8/10/7；`passed=false`；584.8s。
- 判读：换非线性任务，动态神经元仍没赢，反而更低；T4h/k/l/o/p/q 共同说明当前 toy/任务下动态神经元没有预注册要求的增益；T4 完整未过。报告 `t4q_dyn_nonlinear_results.md`。

---

## 18. 审后新增：T3l Transformer 主干全模态选段（失败）

> 审后新增，未经审稿人甲/乙复审；T3l 失败；不改变 T3 cue 选段未过；不发布。


> 审后新增，未经审稿人甲/乙复审；不改变 T3 选段未过；不发布。

### 结果
- 1 层 TransformerEncoder（d=128, 4 heads, FF=512）替代 GRU；任务同 T3c-v8（四块随机序、cue 末尾、目标为选中块最后 class、其他块随机、no_cue）；3 seeds 20261851-53；1500 步；同源 v12。
- full 四模态 .125–.333；no_cue 接近；cue 没学会；`passed=false`；88.8s；报告 `t3l_allmodal_transformer_results.md`。
- 判读：Transformer 主干也没救起来；T3c v1–v11 + T3l 均不能当 cue 选段成立；T3f interleaved 多目标读出仍是正结果，不是 cue 选段。T3 原生全模态 cue 选段仍未过。

---

## 19. 审后新增：T3m 读四段 + cue 路由（结构推论，不是学习选段）

> 审后新增，未经甲/乙复审；不是新训练；不改变 T3c 学习选段未过；不发布。


> 审后新增，未经甲/乙复审；不是新训练；不改变 T3c 学习选段未过；不发布。

### 结论
- T3f（interleaved 四段都问）已过：T3a 353k 车对 text/image/video/audio 四个 MQ 输出位全 1.0。
- T3m 是结构推论：读四段后，按 cue 路由到对应 MQ 输出，**cue 选中输出**可继承 T3f 的 1.0。
- **这不是模型学会按 cue 选段**：路由是确定性索引，不是学出来的；T3c/T3g/T3h/T3i/T3j/T3k/T3l 的学习选段仍全失败。
- 能说：T3 **read-all then route** 的全模态结构可行（T3f 读出 + cue 路由）；不能说 T3 已学会 cue 选段，也不能说完整 T3/6.8M。

---

## 20. 审后新增：T3n T3f 读出 + cue 路由实际测试（过，但非学习选段）

> 审后新增，未经甲/乙复审；T3n 是结构性结果，学习选段仍未过；不发布。


> 审后新增，未经甲/乙复审；不改变 T3c 学习选段未过；不发布。

### 结果
- T3f 四段 interleaved 读出，每段后 MQ；cue 取四模态之一，路由到该模态 MQ logits；3 seeds 20261871-73；T3a 353k；同源 v12。
- T3f 四输出位 A/B/C 均 1/1/1/1；cue 路由选中四模态 A/B/C 均 1/1/1/1；write 1.0；`passed=true`；438.7s；报告 `t3n_t3f_route_results.md`。
- **边界**：路由是确定性索引，不是模型学会按 cue 选段；T3c v1–v11、T3g–T3l 的学习选段仍全失败；不是完整 T3/6.8M。
- 判读：T3 的“读四段 + cue 路由”全模态结构由实际 T3f 模型验证；T3n 是结构/接口结果，不是 T3c 学习选段的结果。

---

## 21. 审后新增：T4n T3n 全模态读出后接 T4a 慢循环（失败）

> 审后新增，未经甲/乙复审；T4n 失败；不发布。


> 审后新增，未经甲/乙复审；不改变 T4 未过；不发布。

### 结果
- 先 T3f 全模态读出 1500 步，再 T4a A→B 无回放 500+500 步，最后只训 slow 回放 300 步；3 seeds 20261901-03；同源 v12。
- no_replay A .6167 / B 1.0；slow_cons A/B 1.0/1.0；base hash same、slow hash changed 均 True；
- 按预注册 no_replay A .6167 > .5、B 1.0 > .5，`T4n_passed=false`；710.5s；报告 `t4n_t3n_then_slow_results.md`。
- 判读：T3n 之后 A 的 no_replay 仍有 .6167、B 1.0；不满足“无回放应低”的杀条件；slow-only replay 把 A/B 拉到 1.0 但起点本来就高，是“回放不坏”不是“回放恢复”；T4n 不是完整 T4；不发布。

---

## 22. 审后新增：T4o T4a A→B 后接 T3n 再慢循环（失败）

> 审后新增，未经甲/乙复审；T4o 失败；不发布。


> 审后新增，未经甲/乙复审；不改变 T4 未过；不发布。

### 结果
- 先 T4a A→B 无回放 500+500，再 T3f 全模态读出 1500，最后只训 slow 回放 300；3 seeds 20261921-23；同源 v12。
- no_replay A .7833 / B 1.0；slow_cons A/B 1.0/1.0；base/slow hash 均变；
- 按预注册 no_replay A .7833 > .5、B 1.0 > .5，`T4o_passed=false`；701.0s；报告 `t4o_t4a_then_t3n_slow_results.md`。
- 与 T4n（T3n 先）两种顺序都不满足“无回放应低”；slow-only replay 都 1.0 但起点都高，只能说明“回放不坏”，不能证明“慢循环恢复”；T4n/T4o 均失败；T4 完整未过；不发布。

---

## 23. 审后新增：T5c 本机最小可生成副脑 + 整车 v0 与开放问题

> 审后新增，未经甲/乙复审；T4 保留但未过；不发布。


> 审后新增，未经甲/乙复审；T4 保留但未过；不发布。

### T5c：本机最小可生成本地模型副脑（链路 smoke 过）
- 本机最小 `Qwen3-Embedding-0.6B` 是嵌入模型，不能当聊天副脑；最小**可生成**模型是 `acestep-5Hz-lm-1.7B`（Qwen3 1.7B，音乐 LM，1,854,243,840 参数，3.7 GB）。
- T4d host（0.3M toy）+ 该本地模型 assistant；只给 prompt、不拿 host state；host final；3 seeds 20261401-03。
- 结果：host final、assistant 标源、host state/mem_field 均不变；`passed=true`；49.3s；JSON `t5c_local_assistant_results.json`。
- **边界**：副脑输出是 bpm/caption，不是通用问答；只证明接线/隔离，不证明质量/大模型/完整 T5；不发布。

### 整车 v0 与开放问题（T4 保留）
- 现在能“上路”的是 **T4d host + T5c 本地副脑** 的 host/assistant smoke；**不是完整 v5 整车**。
- 已单列但未拼进同一台车的部件：T2c 4 槽（359,597 toy）；T3a/T3b/T3f/T3n（353k toy）；T4a–T4o（T4 慢循环/长剪/重载有 toy 正结果）；T5c（本地小副脑）。
- **T4 保留但未过**：T4n（T3n 先）no_replay A .6167/B 1.0；T4o（T4a 先）A .7833/B 1.0；slow_cons 均 1.0 但起点高，不能证明恢复；动态神经元无增益；T4b 失败。
- 开放问题（请读者/同行想办法）：
  1. **T3 学习 cue 选段**：T3c v1–v11、T3g–T3l 连续失败；T3n 只是“读四段 + cue 确定性路由”，不是学习选段。需要什么题目/架构能让模型自己学会按 cue 选段？
  2. **T4 动态神经元**：T4h/k/l/o/p/q 无增益；T4n/T4o 两种顺序慢循环都不能证明恢复。是任务不适合，还是动态神经元/慢循环机制本身不够？
  3. **T5 真实通用副脑**：本机最小可生成模型是音乐 LM，不是通用聊天；真实大模型接口未接。
  4. **统一整车/6.8M**：T2c/T3n/T4/T5c 不在同一模型；6.8M DUMM 未建；没有发布/上传/签名。
- T4 保留，不因 T4 未过停整车；但把上列问题先交给论文讨论；不发布、不吹 AGI。

---

## 24. 审后新增：T3/T4/T5 当前结论与整车 v0（按用户新口径）

> 审后新增，未经甲/乙复审；按用户 2026-12-23 新口径；不发布。


> 审后新增，未经甲/乙复审；不发布。

### T3：T3c 学习选段未过；卡在 cue→块位置绑定
- T3c-ED：cue 模态 `mod_acc` 全 phase **1.0**，class 仍 chance → 不是“分不清模态”。
- T3l2（2 层 Transformer）：失败；T3l2-long（5000 步）：仍失败 → 不是层数/步数。
- T3c-BI / T3l2-BI（block-index 辅助）：block_acc 仍 .177–.365（chance .25）；class 仍低 → block 绑定没学会。
- T3f（四段各问）1.0；T3n（读四段+cue 路由）1.0，但路由是确定性索引，不是学习选段。
- 结论：T3c 学习选段未过；T3 全模态读出结构可由 T3n 走；T3c 留开放问题。

### T4：按用户口径——“实装了，但受技术瓶颈限制、不好用”
- T4c 四阶段慢循环 A/B no_replay .2667 → slow 1.0；T4d 重载、T4e 90% 长剪、T4f/g 恢复/生长、T4i/j 消融有 toy 正结果；
- T4b 失败；T4n（T3n 先）no_replay A .6167/B 1.0；T4o（T4a 先）A .7833/B 1.0：起点高，不能证明慢循环恢复；
- 动态神经元 T4h/k/l/o/p/q 无增益；T4h 只是 GRU 输出后的 128→32→128 ReLU 残差 bank，未进 GRU/fast-slow/NSML；grow/prune 随机；
- 结论：T4 实装，但受技术瓶颈限制、不好用；不写“过”，不写“没做”。

### T5：本机聊天副脑已接
- T5c：`acestep-5Hz-lm-1.7B` 音乐 LM（bpm/caption）；
- T5d：`Qwen2-0.5B` base 文本模型（CosyVoice-BlankEN）；
- **T5e：`Qwen2.5-0.5B-Instruct`（494M，942MB）真正 instruct/chat**；T4d host + 该副脑；3 seeds；host final、state/mem_field 不变；`passed=true`，11.9s。
- 结论：本机聊天副脑已接；仍不是大模型/完整 T5。

### 整车 v0
- 当前“能上路”的 v0 = T4d host + T5e 聊天副脑 smoke；
- T2c（359,597 toy）4 槽、T3a/T3b/T3f/T3n（353k toy）、T4a–T4o 尚未拼进同一台车；6.8M DUMM 未建；
- 开放问题：T3c cue→块绑定；T4 动态神经元/慢循环恢复；T5 大模型；统一整车。

---

## 25. 审后新增：T3c 后三（T3l2-long / T3c-Q / T3c-3L）全失败

> 审后新增，未经甲/乙复审；T3c 学习选段仍未过；不发布。


> 审后新增，未经甲/乙复审；T3c 学习选段仍未过；不发布。

- **T3l2-long**：2 层 Transformer × 5000 步；3 seeds 20262001-03；full A .292–.25、B .167–.292、C .208；no_cue .125–.25；`passed=false`；395.4s；报告 `t3l2_long_results.md`。训练预算不是解释。
- **T3c-Q**：cue 后加显式 MQ query；3 seeds 20262021-23；full A .208–.292、B .1667、C .375；no_cue 逐位相同；`passed=false`；134.9s；报告 `t3c_q_results.md`。cue 仍没被用上；不是 cue 兼 query。
- **T3c-3L**：3 层 Transformer；3 seeds 20262041-43；full A .208–.25、B .25–.333、C .292–.333；no_cue 接近；`passed=false`；176.5s；报告 `t3c_3l_results.md`。3 层也没救。
- 结论：T3c 1/2/3 层、5000 步、显式 query、block-index 辅助全失败；卡点仍是 cue→块位置绑定/选段；T3n 的读四段+确定性路由 1.0（非学习选段）；T3c 学习选段仍未过；不发布。

---

## 26. 审后新增：T3-H 教师指针 / T3-H-P 显式指针 / T3c-P 去教师消融

> 审后新增，未经甲/乙复审；T3-H/T3-H-P 是**教师辅助**，不是原生 T3 通过；T3c 原生学习选段仍未过；不发布。

### 26.1 T3-H 线性指针头 + 教师 block_idx 监督（失败）
- 2 层 TransformerEncoder，末尾 `pointer_head(d→4)`；训练加 `2.0 × CE(pointer_logits, block_idx)`（教师环境标签）；推理用 softmax 指针软读块末表示并混入记忆读/门控/fast/slow。
- 3 seeds 20262041-43，1500 步，同源 v12，toy。
- pointer_acc A .2708 / B .2708 / C .2917；full class 仍 chance；`passed_native=false`；167.5s；报告 `t3h_pointer_teacher_results.md`。
- 判读：只在末尾隐藏上挂线性指针、加教师标签不够；指针需要显式 tag 级结构。

### 26.2 T3-H-P 教师指针 + 显式 tag 指针注意力（通过；教师辅助）
- 指针：`pointer_logits = cue_proj(h2[-1]) · tag_proj(h2[block_tag_positions])^T / sqrt(d)`。
- 训练：pointer CE 用环境 block_idx 教师标签（2.0），并把 `0.5×单热 + 0.5×softmax` 指针混入块末读；class 头独立读 `p @ block_end_h`，不与记忆读/门控/fast/slow 混在一起。
- 推理只用 cue 预测 pointer；3 seeds 20262041-43×1500；784,037 toy；同源 v12。
- 结果：full 四模态全 3 seeds×3 phases **1.0**；pointer_acc 全 **1.0**；pointer_acc_no_cue A .25/B .25/C .2604（chance）；oracle class 全 1.0；`passed_native=false`（no_cue class 存在目标残留泄漏/偏置，不是干净零信息对照）；136.0s；报告 `t3h_pointer_attention_results.md`。
- 判读：在“教师指针监督 + 显式 tag 指针注意力 + 独立块末读头”下，cue→块位置绑定与 class 读取可到 1.0；学生缺的是可学的 tag 级指针结构和教师指针信号，不是模态识别、层数或步数。符合“副脑教会小家伙”的方向；但当前教师是环境 block_idx 标签，不是真副脑，所以只记为 T3-H-P，不改称原生 T3。

### 26.3 T3c-P 去教师消融（失败；原生学习选段仍未过）
- 同 T3-H-P 显式指针架构，去掉 pointer 教师 CE、去掉教师强制指针混合，只留 class loss。
- 3 seeds 20262041-43：seed1 pointer 1.0/full 1.0；seed2 pointer 0.0/full .25–.5；seed3 pointer .5/full 部分高（class2 1.0）；mean pointer .5/.5/.5；mean full A .458–.75、B .542–.792、C .542–.833；`passed_native=false`；127.5s；报告 `t3c_native_pointer_results.md`。
- 判读：显式指针架构单独训练不稳定；教师指针监督是把 T3-H-P 拉到稳定 1.0 的关键。原生 T3c 仍未过。

### 26.4 对整车结论的影响
- T3 宏观结论不变：T3c 原生学习选段未过；T3n 的读四段 + 确定性路由 1.0（不是学习选段）。
- 新增一条**教师辅助**可走路线：T3-H-P 说明“副脑/教师给 block_idx 指针标签 + 学生显式 tag 指针 + 独立块末读头”可到 1.0；后续需要把环境标签换成真副脑的指针答案，并把教师信号限定在训练/审核链，不改写为原生 T3 结果。
- T4/T5 结论不变：T4 按用户口径“实装了，但受技术瓶颈限制、不好用”；T5 本机 Qwen2.5-0.5B-Instruct 聊天副脑已接但非大模型/完整 T5；不发布、不投稿、不写评论。

### 26.5 T3-H-P2：教师 pointer CE、去掉单热混合（通过；教师辅助）
- T3-H-P 的消融：保留显式 tag 指针注意力与 `2.0×CE(pointer_logits, block_idx)`，但训练期不再把 `0.5×onehot` 混入块末读；class 头只从 `softmax(pointer)` 的块末读路径学。
- 3 seeds 20262041-43×1500；784k 级 toy；同源 v12。
- 结果：full 四模态全 3 seeds×3 phases **1.0**；pointer_acc 全 **1.0**；pointer_acc_no_cue A .2604/B .25/C .2396（chance）；`passed_native=false`（no_cue class 有目标残留泄漏/偏置）；138.8s；报告 `t3h_pointer_ce_only_results.md`。
- 判读：T3-H-P 的 1.0 **不依赖**训练期单热读混合；教师只需提供 pointer CE 标签，class 头能从 softmax 指针的块末读路径学会。教师仍是环境标签，不是真副脑；不改称原生 T3。

### 26.6 T3c-SS：自监督 pointer CE（按 T3c-SS 预注册通过；不是原 T3c v8 无辅助重跑）
- 显式 tag 指针同 T3-H-P2；**pointer CE 标签由输入自身现算**：`pidx = argmax_i(block_tag[i] == cue_tag)`；训练损失不使用 `ep["block_idx"]`（仅评估诊断用），无外部教师标签、无单热读混合。
- 3 seeds 20262041-43×1500；2 层 Transformer；同源 v12；toy。
- 结果：full 四模态全 3 seeds×3 phases **1.0**；pointer_acc 全 **1.0**；pointer_acc_no_cue A .2604/B .25/C .2396（chance）；152.7s；报告 `t3c_self_pointer_results.md`。
- `passed_native=false` 是沿用原 T3c v8 的 no_cue class≤.40 判据，而 no_cue class 有目标 class 残留/class 头偏置泄漏，不是干净零信息对照；按本实验预注册的 T3c-SS 判据（full≥.70 且 pointer≥.90）：通过。
- 判读：显式 tag 指针 + 自监督 tag-match CE 就够，T3-H-P/P2 的收益不需要外部教师标签；但这是 toy 四块 class 任务，不改称原 T3c v8 无辅助通过，也不改称完整 T3（未做音频语义/新源/6.8M/整车）。

### 26.7 T3c-SS 新种子复测（通过；自监督指针辅助）
- 只用未用过的新 seeds **20262101-03**，对应 T2 seeds 20262111-13；其余完全同 T3c-SS（显式 tag 指针、输入现算 `pidx=argmax_i(tag_i==cue_tag)`、训练不用 `ep["block_idx"]`、无单热混合、2 层 Transformer、1500 步、同源 v12、toy）。
- 结果：full 四模态全 3 seeds×3 phases **1.0**；pointer_acc 全 **1.0**；pointer_acc_no_cue 全 **.25**；132.8s；报告 `t3c_self_pointer_rep_results.md`。
- `passed_native=false` 仍沿用旧 T3c v8 的 no_cue class 判据；no_cue class 本次是每个 seed 固定偏向一个 class（seed1 class0、seed2 class1、seed3 class3）的退化解码，不是干净零信息对照。按 T3c-SS 预注册判据（full≥.70 且 pointer≥.90）：通过。
- 判读：新种子同样 full/pointer 1.0，排除原 seeds 20262041-43 的偶然性；但仍只改称 T3c-SS 自监督指针辅助通过，不改称原 T3c v8 无辅助通过/完整 T3。不发布。

### 26.8 T3c-SS wrong-cue 控制（通过；cue 因果控制）
- 同 T3c-SS 训练（3 seeds 20262041-43、2 层 Transformer、1500 步、自监督 pointer CE）；评估时把末尾 cue 换成**下一个模态 tag**（wrong_cue），目标 class 不变。
- 结果：full 四模态全 3 seeds×3 phases **1.0**；wrong_cue 四模态 class 全 **0.0**；pointer_acc 全 **1.0**；pointer_acc_wrong_cue 全 **0.0**；no_cue pointer 约 chance；127.2s；报告 `t3c_self_pointer_wrongcue_results.md`。
- 判读：wrong_cue 下 pointer 指向错块、class 掉到 0，说明模型确实按 cue 选块，不是靠“无 cue 也能从别处读到 class”的捷径；旧 no_cue class 的固定偏置是退化行为，不是 full 能力的来源。仍是 T3c-SS toy 四块 class 任务，不改称原 T3c v8 无辅助通过/完整 T3；不发布。

---

## 27. 审后新增：T3U 统一读车（toy：memory 写读 + cue 选段同车）

> 审后新增，未经甲/乙复审；toy 预注册通过；不是完整 T3/6.8M/T4/T5/整车；不发布。

### 27.1 结构
- 同一 1 层 GRU（386,977 参数 toy）中：四个模态块（随机序、cue 末尾、自监督 tag 指针）+ 两条事实 `[MW,MK,k,MV,v]` 的写头生成 memory + cue 前一个 memory 查询位置 + cue 选段 class 读。
- 损失：class CE + memory CE + key/value write CE + 2.0×自监督 pointer CE（`pidx=argmax_i(tag_i==cue_tag)`，训练不用 `ep["block_idx"]`；无单热读混合）；memory 读用 T3a 的 reader + gated + fast/slow；class 头独立读 `softmax(pointer)@block_end_h`。
- 3 seeds 20262041-43；T2 seeds 20262051-53；1500 步；同源 v12；toy。

### 27.2 结果（3 seeds 均值）
| 项 | A | B | C |
|---|---|---|---|
| class full（四模态） | 1.0 四路 | 1.0 四路 | 1.0 四路 |
| pointer_acc | 1.0 | 1.0 | 1.0 |
| memory full | 1.0 | .875 | .8333 |
| memory no_memory | .0833 | .0833 | .0417 |
| memory corrupt | .0417 | .125 | .0833 |
| wrong_cue class（四模态） | 0 四路 | 0 四路 | 0 四路 |
| wrong_cue pointer_acc | 0.0 | 0.0 | 0.0 |

- key/value 写头评估（full）3 seeds×3 phases 全 **1.0 / 1.0**；`passed=true`（按 T3U 预注册判据）；532.4s；报告 `t3u_unified_results.md`。

### 27.3 判读与边界
- 在同一辆 toy 车里，T2/T3a 的“事实→写头生成 memory→查询 memory”与 T3c-SS 的“cue 选段→读块末 class”同时成立；memory 因果控制（no_memory/corrupt 掉落）和 cue 因果控制（wrong_cue 掉落）都通过。
- 这说明至少在一个 toy 任务上，自监督 tag 指针 + 统一序列的 NSML memory 读 + 独立块末读头可以共存；T3U 按预注册通过。
- **边界**：仍是同源 v12、四块 class + 两槽 memory 的 toy；没有音频语义、新源/held-out、6.8M、T4 慢循环、T5 副脑、整车；不改称原 T3c v8 无辅助通过/完整 T3；不发布。

### 27.4 T3U 新种子复测（未全过；class/cue 复现，memory 一项未达线）
- 新 seeds **20262201-03**；T2 seeds 20262211-13；其余同 T3U；3 seeds×1500；同源 v12；toy。
- 结果：class full 四模态全 **1.0**；pointer_acc 全 **1.0**；wrong_cue class/pointer 全 **0.0**；memory no_memory **.0–.0833**、corrupt **.0833–.25**；memory full 均值 A .75 / B .875 / C .875，但 **seed 20262201 memory full A = .625 < .70**；`passed=false`；511.1s；报告 `t3u_unified_rep_results.md`。
- 判读：cue 选段与统一车结构复现；**统一车的记忆读稳定性不足**（A 组/seed 方差），不能宣称 T3U 可重复通过；T3U 原 seeds 通过、新种子复测未过。仍为 toy，不改称完整 T3/6.8M/T4/T5/整车；不发布。

### 27.5 T3U 记忆损失加权诊断（seed 20262201，失败）
- 预注册 `t3u_mem2_seed1_pre_registration.md`；单 seed 诊断，不作为 T3U-v2 通过证据；唯一改动：memory CE 权重 1.0→2.0；1 层 GRU toy，seed 20262201，1500 步，同源 v12。
- 结果：class full 四模态全 1.0；pointer_acc 全 1.0；wrong_cue class/pointer 全 0；memory full A .375 / B .625 / C .75；memory no_memory .0/.125/.125；corrupt .25/.25/.125；`passed=false`；174.5s；报告 `t3u_mem2_seed1_results.md`。
- 对照 T3U 复测同 seed：原 memory full A .625 / B .875 / C .875；加权后反而更低。
- 判读：把 memory CE 权重加大没有修复 seed 20262201 的记忆读；问题不只是损失权重不足。下一步未做：检查 memory 查询位置/读出路径（qmem 的 reader/gated/fast-slow 混合、隐藏事实后的信息可达性），或把记忆读与 class 读分离训练/分别评估。T3U 新种子复测仍未全过；不发布。

### 27.6 T3U memory query 位置诊断（qkey 位置，seed 20262201）
- 预注册 `t3u_qk_read_seed1_pre_registration.md`；单 seed 诊断，不作为 T3U-v2 通过证据；唯一改动：memory query 从 `[MQ,qk,PAD]` 的 PAD 改为 `[MQ,qk]` 的 qkey 位置（T3a 用过的方式）；其余同 T3U。
- 结果（seed 20262201）：class full 四模态全 1.0；pointer_acc 全 1.0；memory full A 1.0 / B .75 / C .875；memory no_memory .0/.125/.125；corrupt .125/.0/.0；wrong_cue class 全 0；`passed=true`（按 T3U 判据）；178.4s；报告 `t3u_qk_seed1_results.md`。
- 对照同 seed 原布局 memory full A .625/B .875/C .875：改 qkey 位置后 A 从 .625 → 1.0，B .75，C .875。
- 单 seed 诊断；需 3 seeds 新预注册复测（见 §27.7）。

### 27.7 T3U-v2：memory query 读 qkey 位置（3 新 seeds，按预注册通过；toy）
- 预注册 `t3u_v2_qk_pre_registration.md`；同 T3U，但 memory query 为 `[MQ,qk]`、目标在 qkey 位置，去掉其后的 PAD；3 个新 seeds **20262301-03**，T2 seeds 20262311-13；1500 步；1 层 GRU 386,977 toy；同源 v12。
- 结果（3 seeds 均值）：class full 四模态全 **1.0**；pointer_acc 全 **1.0**；memory full A .9167 / B 1.0 / C .875（逐 seed 每 phase ≥.875）；memory no_memory .0417/.1667/.125；memory corrupt .125/.0/.1667；wrong_cue class/pointer 全 **0.0**；`passed=true`；510.1s；报告 `t3u_v2_qk_results.md`。
- 判读：把 memory query 读位置改回 T3a 用过的 qkey 位置后，新 3 seeds 的 T3U 统一读车全部过线；class/cue 选段 1.0，memory full .875–1.0，memory 与 cue 因果控制都通过。T3U-v2 新 3 seeds 过线；T3U 原布局新种子复测未全过（seed 20262201 memory A .625）仍保留。仍为 toy，不改称完整 T3/6.8M/T4/T5/整车；不发布。

### 27.8 T3U-v2-4slot：统一读车 4 槽 memory（3 新 seeds，按预注册通过；toy）
- 预注册 `t3u_v2_4slot_pre_registration.md`；同 T3U-v2（qkey 位置 memory query），唯一改动 `slots=4`（4 条事实、4 槽 memory，query 从 4 个 key 随机选）；新 seeds **20262401-03**，T2 seeds 20262411-13；1500 步；1 层 GRU 386,977 toy；同源 v12。
- 结果（3 seeds 均值）：class full 四模态全 **1.0**；pointer_acc 全 **1.0**；memory full 全 **1.0**；memory no_memory .0833/.0417/.0417；memory corrupt 全 **0.0**；wrong_cue class/pointer 全 **0.0**；`passed=true`；530.9s；报告 `t3u_v2_4slot_results.md`。
- 判读：统一读车在 4 槽 memory 上同样通过，比 2 槽更接近 T2c formal 4-slot 的槽数；仍是 toy（4 块 class + 4 槽 memory；未做改写/覆盖/跨会话、T4 慢循环、T5 副脑、6.8M、整车），不改称完整 T3；不发布。

---

## 28. 审后新增：NSML 本体 / NSML 模态 / 计算权重三层口径

> 设计口径，不是已实现证据；不发布。回应“NSML 本身不会忘、只是降权尘封，某天还能回来；NSML 模态呢”。

### 28.1 三层必须分开
1. **NSML 本体（账本/图）**：只增不删的节点、边、版本、provenance。降权/尘封只是访问权重或状态变化；旧节点和旧边仍在，可按索引/指针/图遍历重新唤醒。
2. **NSML 模态（活跃工作集）**：每一轮被唤醒进统一 token 场的记忆子集，是 NSML 本体在当前上下文的窗口/投影，容量有限；窗口里的 token 可被挤出/替换、注意力权重可衰减。
3. **计算权重（动态突触）**：fast/slow、动态神经元、长剪等算子②的计算权重；衰减/剪枝是功能性遗忘，不是 NSML 本体。

### 28.2 当前 toy 的真实边界
- T3U/T3U-v2/T3U-v2-4slot 的 2/4 个 memory 槽是**活跃工作区**，不是 NSML 本体；T3U-v2-4slot 通过只证明工作记忆写读与 cue 选段同车。
- T2c formal 4-slot 的 rewrite 是直接改当前槽值；当前布局没有“旧值归档—尘封—回取”的机制，不能支持“NSML 本体不忘”。
- T4e 的 90% 长剪剪的是 slow 矩阵，不是 NSML 本体。
- 因此当前结果不能宣称 NSML 本体非破坏性保留；若论文这样写，就是自相矛盾/致命点。

### 28.3 防止“降权/尘封”变成致命缺陷的五条
1. 活跃窗口与本体分离：驱逐/尘封时写入归档，不删除；槽只是当前激活视图。
2. 写回/纠正版本化（append-only）：新节点/边标 `supersedes` 旧节点，旧版本保留；`overwrite` 只覆盖当前工作槽，不覆盖本体账本。
3. 归档回取路径：检索必须能按索引/指针/图遍历/访问权重重新唤醒；不能只靠当前序列的 token 窗口。
4. 状态持久化：`state_dict`/跨会话不能只存 `mem_field`；还要存归档索引、访问权重、provenance、版本与 supersede 链接。
5. 评估口径：测尘封后重召回、旧值保留、唤醒延迟；不能只测活跃槽准确率。

### 28.4 结论
NSML 本体不该忘；NSML 模态可以“当前不活跃”；动态权重可以衰减/剪枝。三层不混且归档可回取，则无致命缺陷；把降权/尘封实现成删除、覆盖、剪边，或把整库塞进固定活跃槽，才会致命。当前 toy 未实现这五条，不能拿 T2c/T3U/T4e 的结果冒充 NSML 本体非破坏性保留。

### 28.5 NSML-A1 库级归档/尘封/回取契约测试（通过；不是神经模型）
- 预注册 `nsml_archive_contract_pre_registration.md`；代码 `nsml_archive_contract.py`；库级契约，不是 T2c/T3U 神经模型证据。
- 6 条不变量全 true：I1 版本化不删旧（k2 旧值 v2 保留，status=superseded，history 2 条）；I2 活跃容量 4，写第 5 个 key 时 k0 入 dust 但仍在节点表；I3 两次 decay 不删节点（node_count=6），归档 recall 仍返回 k0=v0、k1=v1、k2=v2_new、k3=v3、k4=v4；I4 `revive(k0)` 后 k0 回活跃窗口，`recall_active(0)=v0`；I5 `state_dict()`→JSON→`load_state_dict()` 后节点/值/状态/权重/history 一致；I6 无 `delete` API，节点 id 只增不减。
- 结果 `passed=true`；报告 `nsml_archive_contract_results.md`、JSON `nsml_archive_contract_results.json`。
- 边界：证明“本体只增不删 + 活跃窗口分离 + 降权尘封可回取 + 状态往返”的库级机制可实现；不是神经模型；T2c/T3U 的活跃槽 rewrite 仍未接归档，不能拿本测试冒充 T2c/T3U/NSML 模态已接入。下一步未做：把 T2c/T3U rewrite/overwrite 改为 append-only+supersedes，并接尘封重召回评估。不发布。

### 28.6 NSML-A2 流式分页契约测试（通过；库级，不是神经模型）
- 预注册 `nsml_paged_stream_pre_registration.md`、代码 `nsml_paged_stream.py`；库级契约，不是 T2c/T3U 神经模型证据。
- page_size=4、active_pages=2，连续写 30 个 token：共 8 页（1–7 各 4 token，第 8 页 2 token）；活跃窗口 active=[7,8]、dust=[1,2,3,4,5,6]；所有 dust 页仍在页表；**按页 ID 拼接 == 原始 30 token**；page1 可取回，`revive_page(1)` 后回活跃；`state_dict`→JSON→`load_state_dict` 后 tokens/页/状态/active 一致（加载时把 JSON 字符串化的页 key 归一化回 int）；无 delete API。
- 6 条不变量全 true；`passed=true`；报告 `nsml_paged_stream_results.md`、JSON `nsml_paged_stream_results.json`。
- 边界：只证明库级“页满归档、活跃窗口有界、写入不丢、旧页可回取、状态往返、无删除 API”；T3U/T2c 的生成/活跃槽尚未接分页协议，不能拿本测试冒充模型流式写入安全。不发布。

### 28.7 分发约束与 NSML-A3 自包含本地持久化（库级）
- 用户 2026-12-23 口径：小家伙分发出去**没有四人在用的外部 NSML，也不依赖外部 RAG**。因此每只小家伙必须自带**本地 NSML 本体**（随发布包的 append-only 归档/页表，空库起步）；NSML 模态是这份本地本体的有界活跃窗口。四人共用机器 NSML 只能是可选同步/备份，不能是运行时依赖。若发布物只有权重/单文件、不带本地归档，就不能承诺无限不忘；必须附带本地归档目录/状态文件，或承认容量上限。
- 预注册 `nsml_local_store_pre_registration.md`；代码 `nsml_local_store_contract.py`；库级契约，不是神经模型。
- 结果：archive + paged stream 的 state_dict 写入**一个本地 JSON**（`nsml_local_store_file.json`，1802 bytes）；丢弃内存对象后只从该文件恢复；archive node_count=6、旧值 v2 与新值 v2_new 保留、history(2) 2 条、recall 5 key 全正确；stream 8 页、30 token 拼接无损、active=[7,8]、dust=[1..6]、page1 可回取并 revive；AST 检查脚本无 requests/urllib/http/httpx/socket 导入；无 URL/外部路径字段；`passed=true`；报告 `nsml_local_store_results.md`、JSON `nsml_local_store_results.json`。
- 边界：证明 NSML 本体可作为本地自包含归档文件带着走；仍是库级；神经模型的活跃槽尚未接该本地归档，T2c/T3U 仍未实现分发版自带 NSML，不能拿本测试冒充模型集成。不发布。

### 28.8 首次开口建自己的原生 NSML（NSML-A4，库级）
- 用户 2026-12-23 口径：机器上四人用的 NSML 是给家里用的，不是小家伙的；小家伙分发出去没有外部 NSML/RAG，**第一次开口就要建自己的原生 NSML 库**。
- 预注册 `nsml_bootstrap_pre_registration.md`；代码 `nsml_bootstrap_contract.py`；库级契约，不是神经模型。
- 结果：出生前空（无文件、bootstrapped=false、0 节点/0 token）；首次 `utter("你好","你好，我在")` 创建本地 store 与根节点（`meta:model_id`、`meta:born_utterance=first`），写入首轮 11 token；第二轮长文本后 222 token / 56 页，active=[55,56]、dust=[1..54]，首轮 archive 与首轮 token 仍可回取；从本地 JSON 新建对象重载一致；无网络库导入、无 URL/外部路径/store_path/RAG 字段；`passed=true`；报告 `nsml_bootstrap_results.md`、JSON `nsml_bootstrap_results.json`、本地 store 示例 `nsml_first_utterance_store.json`（7959 bytes）。
- 边界：只证明库级“首次开口建本地 NSML、首轮写入、追加分页不丢、本地重载、无外部依赖”可实现；神经模型（T2c/T3U）的活跃槽尚未接这套原生 NSML；共享家用 NSML/RAG 不是它的依赖；不发布。

---

## 29. 审后新增：T3U-NSML-S（模型生成 memory 页接入本地原生 store 壳层）

### 29.1 设置
- 预注册 `t3u_nsml_store_pre_registration.md`；基于 T3U-v2-4slot（4 槽 memory、qkey 位置 query、自监督 tag 指针、四模态 cue 选段）；3 新 seeds **20262601-03**，T2 seeds 20262611-13；1500 步；1 层 GRU 386,977 toy；同源 v12。
- 新增：模型内 `nsml_pages` buffer（8000×8 long，初始 -1）与 `nsml_count` buffer；每训练步把 `mem_field`（4 key + 4 value）追加到 count 位置，不覆盖旧页；空库起步；`state_dict` 含两 buffer；无外部 NSML/RAG。

### 29.2 结果（3 seeds）
- T3U 原判据全过：class full 四模态全 **1.0**；pointer_acc 全 **1.0**；memory full 均值 A **.9583** / B **1.0** / C **.9583**（逐 seed 每 phase ≥.875）；no_memory .125/.0/.125；corrupt 全 **0**；wrong_cue class/pointer 全 **0**；`passed_t3u=true`。
- store 壳层全过：每 seed `nsml_count=1500`（每训练步 1 页）；page0/last page 合法（key 0..127、value 453..468）；`state_dict` 含 `nsml_pages`/`nsml_count`；新 `T3U()` load 后 count/page0/last 完全一致；`passed_store=true`。
- 逐 seed page0：20262601 [113,454,0,466,59,456,86,455]；20262602 [31,464,48,464,77,459,66,464]；20262603 [59,461,48,459,1,459,104,459]。
- 总 `passed=true`；597.0s；报告 `t3u_nsml_store_results.md`、JSON `t3u_nsml_store_results.json`。

### 29.3 边界
- 证明模型训练时能把生成 memory 页追加到自己的本地 buffer（只增不删、空库起步、进 state_dict 并可重载），T3U 性能未掉线。
- **没有训练神经从归档读回旧页（retrieval）**——T3U 仍只读 4 个活跃槽；`nsml_pages` 是本地 store 壳层。不能把本结果说成完整 NSML 模态或分发版已接分页归档；不发布。

---

## 30. 审后新增：T3U-NSML-R（神经从本地归档页读回）

### 30.1 设置
- 预注册 `t3u_nsml_read_pre_registration.md`；基于 T3U-NSML-S；3 新 seeds **20262701-03**，T2 seeds 20262711-13；1500 基座步 + 300 读头步；1 层 GRU toy；同源 v12。
- 读头：`arc_q=Linear(128,128)`、`arc_head=Linear(128,525)`；基座冻结后只训练这两个参数；给页 tokens 与 query key，注意力读 4 个 key、取对应 value，输出 value token（标签来自页自身，自监督）。
- 读头训练：300 步 batch=64，页 0..1199 采样、slot 随机；评估 holdout pages 1200..1499 × 4 槽；另测 page0 4 槽。

### 30.2 结果（3 seeds）
- T3U 原判据全过：class full 四模态全 **1.0**；pointer_acc 全 **1.0**；memory full 均值 A **1.0** / B **.9583** / C **1.0**；no_memory .0833/.0/.1667；corrupt 0/.0417/0；wrong_cue class/pointer 全 **0**；`passed_t3u=true`。
- store 壳层：每 seed `nsml_count=1500`、page0 合法、`state_dict` 含 `nsml_pages`/`nsml_count`、重载一致；`passed_store=true`。
- 神经归档读回：holdout pages 1200..1499 的 4 槽 value token 准确率 **每 seed 每槽 1.0，mean=1.0**；page0 4 槽 20262701 1.0、20262702 .75、20262703 .75；新 `T3U()` load 后 archive 指标一致；基座参数冻结前后未变（`archive_base_unchanged=true`）；`arc_q`/`arc_head` 在 state_dict；`passed_archive=true`。
- 总 `passed=true`；633.2s；报告 `t3u_nsml_read_results.md`、JSON `t3u_nsml_read_results.json`。

### 30.3 边界
- 证明本地 `nsml_pages` 里的归档页可被一个**神经读头**按 query key 读回；基座 T3U 未因训练读头改变；state_dict 可重载。
- 仍不是完整 NSML 对话模态：归档页是 8-token toy 页（4 key+4 value），读头训练在基座冻结后单独进行；不是生成过程中自动分页/尘封/召回，也没有多轮对话、跨会话旧版本恢复或分发版接入。不发布。

### 30.4 page0 key 碰撞诊断
- 从 `t3u_nsml_read_results.json` 的 page0 tokens 检查：20262701 page0 keys [21,84,29,71] 无重复 → page0 4槽 1.0；20262702 keys [49,12,54,54]、20262703 keys [102,56,101,56] 有重复 key → page0 4槽均 .75；last page keys 都无重复，holdout pages 1200..1499 四槽全 1.0。
- page0 是训练第 1 步（key head 未训练）写出的第一页；归档页原样保留后，按 query key 读同页时重复 key 对应两个 value，产生歧义。**归档 key 不是唯一节点 ID**：按 key 回取需带 page+slot/node ID，或碰撞时分配唯一节点/保留旧版本；否则“按 key 回取”有歧义。
- T3U-NSML-R 主判据（holdout 4槽 mean≥.90）仍过；本诊断保留为已知歧义，不改 `passed`；诊断 `t3u_nsml_read_dupkey_diagnostic.md`。下一步未做：读头 query 增加 page+slot/node ID，或写入碰撞时分配唯一节点 ID 并保留旧节点。不发布。

### 30.5 NSML-A5 唯一节点 ID / key 碰撞契约（库级）
- 预注册 `nsml_node_id_pre_registration.md`；代码 `nsml_node_id_contract.py`；库级契约，不是神经模型证据。
- 结果：同 key 写 v1/v2/v3 → node id 1/2/3，history 3 条全保留；`recall("k")=v3`、`recall_active("k")=v3`；`recall_node(1/2/3)=v1/v2/v3`；page0 碰撞 [49,12,54,54]/[461,464,461,453] 写入 node id 4/5/6/7，按 node id 四值全对，`history(54)=[461,453]`、`recall(54)=453`；state_dict→JSON→load 保留 7 节点/历史；无 delete；`passed=true`；报告 `nsml_node_id_results.md`、JSON `nsml_node_id_results.json`。
- 边界：证明归档层可用唯一 node ID 解决 key 碰撞（同 key 保留全部版本、node ID 精确回取、key 取最新/全历史）；T3U 读头仍按 query key 读 4 槽，尚未改 page+slot/node ID；本契约不改变 T3U-NSML-R 的 `passed=true` 与 page0 .75 诊断。不发布。

### 30.6 T3U-NSML-R2：node-ID（page+slot）消歧归档读回（3 新 seeds，按预注册通过；toy 读回壳层）
- 预注册 `t3u_nsml_read_node_pre_registration.md`；3 新 seeds **20262801-03**，T2 seeds 20262811-13；基座 T3U-NSML-S 1500 步 + 冻结基座后读头 300 步；1 层 GRU toy；同源 v12。
- 读头：`arc_q`、`arc_slot=Embedding(4,d)`、`arc_head`；`archive_logits(pages,slots)`：key context = `embed(keys)+arc_slot[0..3]`，query = `arc_q(embed(qk))+arc_slot[slot]`，注意力读 4 槽 value，`arc_head(q+gated)` 输出 value token；node-ID（page+slot）消歧同页重复 key。
- 结果（3 seeds）：class full 四模态全 **1.0**；pointer_acc 全 **1.0**；memory full A **1.0** / B **.9167** / C **1.0**；no_memory .125/.0/.0417；corrupt 全 **0**；wrong_cue class/pointer 全 **0**；store count=1500、重载一致；holdout pages 1200..1499 四槽 mean 全 **1.0**；**page0 四槽 mean 全 1.0**（seed 20262802/03 也有重复 key，但 node-ID 消歧后不再掉到 .75）；基座参数未变；state_dict 含 `arc_q`/`arc_slot`/`arc_head`；`passed=true`（t3u/store/archive 全 true）；633.4s；报告 `t3u_nsml_read_node_results.md`、JSON `t3u_nsml_read_node_results.json`。
- 边界：仍是 8-token toy 页读回壳层；读头在基座冻结后单独训练；不是生成过程中自动分页/尘封/召回，也不是多轮对话/跨会话旧版本恢复/分发版接入；不发布。

### 30.7 T3U-NSML-reload：模型 + 本地归档跨进程重载（3 新 seeds，通过；toy 壳层）
- 预注册 `t3u_nsml_reload_pre_registration.md`；3 新 seeds **20262901-03**，T2 seeds 20262911-13；训练同 T3U-NSML-R2（node-ID 消歧读头 + 本地 `nsml_pages`），每 seed 保存本地 `nsml_reload_ckpts/seed_*.pt`（约 2,411,238 bytes）+ `t3u_nsml_reload_meta.json`。
- 重载脚本 `t3u_nsml_reload_eval.py` 在**独立 Python 进程**里只读本地 ckpt，新建 `T3U()`、load state_dict，重算 T3U full/no_memory/corrupt/wrong_cue + `eval_archive`。
- 结果：3 个 ckpt 本地存在；加载后每 seed `nsml_count=1500`、page0/last 一致、`state_dict` 含 `nsml_pages`/`nsml_count`/`arc_q`/`arc_slot`/`arc_head`；重载后的 T3U 指标与原 meta **完全一致**；archive holdout pages 1200..1499 四槽 mean 全 **1.0**、page0 四槽 mean 全 **1.0**；`passed=true`；训练 540.0s；报告 `t3u_nsml_reload_results.md`、JSON `t3u_nsml_reload_results.json`。
- 边界：证明模型 state_dict + 本地 `nsml_pages` + 读头参数可从本地文件在新进程恢复，任务指标与归档读回不变；含“开新窗口不丢记忆”的 toy 壳层证据。仍是 8-token toy 页/T3U toy 读回壳层；没有生成中自动分页/尘封/召回、多轮对话、跨会话旧版本恢复、分发版接入或外部 NSML/RAG；不发布。

### 30.8 T3U-NSML-first：模型首次前向自建本地 NSML 页（3 seeds，通过；模型壳层）
- 预注册 `t3u_nsml_first_pre_registration.md`；3 seeds 20263001-03 / T2 seeds 20263011-13；1 层 GRU toy；同源 v12。
- 新建 `T3U()`：`nsml_count=0`、`nsml_pages` 全 -1；第一次 `model.train(); run(ep)` 写 page0（count=1）；第二次 run 追加 page1（count=2），page0 不变；page0 == 第一次 `mem_field`，key 0..127 / value 453..468 合法；`state_dict` 含 `nsml_pages`/`nsml_count`，新 T3U load 后 count/page0/page1 一致。
- 结果：3 seeds 全过，`passed=true`；报告 `t3u_nsml_first_results.md`、JSON `t3u_nsml_first_results.json`。
- 边界：只验模型壳层“从空库首次前向建 page0、追加不覆盖、重载保留”；不是训练后性能/完整 NSML 模态/生成中自动分页/尘封/召回/多轮对话/分发版；不依赖外部 NSML/RAG/副脑；不发布。

---

## 31. 审后新增：T4r（T3U-NSML 上只训 slow 的 replay ΔW）

### 31.1 设置
- 预注册 `t4r_t3u_slow_pre_registration.md`；3 新 seeds **20263101-03**，T2 seeds 20263111-13；基座 T3U-NSML-S 1500 步；1 层 GRU toy；同源 v12。
- 慢循环最简形式：`model.eval()`；除 `slow` 外全部参数冻结；只优化 `slow`（lr=1e-3），A/B/C 回放 300 步；loss 同基座（class+mem+key+value+2×pointer）；eval 模式使 `fast` 不更新、`nsml_pages` 不追加。

### 31.2 结果（3 seeds）
- 回放后 T3U 判据全过：class full 四模态全 **1.0**；pointer_acc 全 **1.0**；memory full A/B/C 全 **1.0**；no_memory .0833/.0417/.0833；corrupt 全 **0**；wrong_cue class/pointer 全 **0**。
- store 稳定：每 seed `nsml_count_after_slow=1500`、page0 回放前后不变。
- slow 慢循环：每 seed `slow_changed=true`、`base_params_unchanged=true`（除 slow/fast 外基座 hash 未变）、`nsml_stable_after_slow=true`。
- 总 `passed=true`；551.8s；报告 `t4r_t3u_slow_results.md`、JSON `t4r_t3u_slow_results.json`。

### 31.3 边界
- 证明 T3U-NSML 上“只训 slow 的 replay ΔW”可跑：slow 被更新、基座参数不动、T3U 任务不塌、本地 NSML 页不被回放重写/追加。
- 不是完整 T4：没有 no-replay 对照/睡觉/长剪/grow-prune/多轮持续学习，不能宣称“slow 回放提升/解决遗忘”，只说明最简 slow-only 回放在该 toy 车上可执行且无退化；不发布。

---

## 32. 审后新增：V5 toy car smoke（同一台 386,977+arc toy 的端到端 smoke）

### 32.1 设置
- 预注册 `v5_toy_car_smoke_pre_registration.md`；使用本地 `nsml_reload_ckpts/seed_20262901-03.pt`（3 seeds）；1 层 GRU 386,977+arc toy；同源 v12；不训练，只加载 ckpt。
- 加载 T3U-NSML-R2（含 `nsml_pages` 1500 页、`arc_q`/`arc_slot`/`arc_head`）→ 一个 `build_unified(... phase="A", modality=0, cls=0)` → `train()` 前向 → 高置信 class/mem → 写回 page1501 → state_dict 重载 → 小规模 full/no_memory/corrupt/wrong_cue。

### 32.2 结果（3 seeds 全过）
- 前置：每 seed 本地 ckpt count=1500、`eval_archive` holdout/page0 均 1.0。
- 输出：mem_conf **.9997/.9994/.9990**、class_conf **.9996/.9997/.9994**，class/mem argmax 全对且 softmax max ≥.90。
- 写回：count **1500→1501**，page1501 == `mem_field`（key 0..127 / value 453..468 合法），page0 未覆盖。
- 重载：新 `T3U()` load 后 count=1501、page0/page1501 一致、state 含 pages/count/arc_*；archive 仍 1.0/1.0；小规模 full class 全 ≥.70、pointer ≥.90、memory ≥.70，no_memory/corrupt ≤.40，wrong_cue class ≤.25。
- `passed=true`；报告 `v5_toy_car_smoke_results.md`、JSON `v5_toy_car_smoke_results.json`。

### 32.3 边界
- 证明同一台 386,977+arc toy 车可串起：输入→读→NSML store/写回→输出→旧页回取→state_dict 重载；高置信是 toy class/mem softmax。
- 不是 6.8M；不是主动生成/多轮对话；不是完整 T3/T4/T5/出厂；不含副脑/外部 NSML/RAG；不发布。

---

## 33. 审后新增：V5 toy car confidence-gated writeback（toy 壳层）

### 33.1 设置
- 预注册 `v5_toy_car_gate_pre_registration.md`；3 local ckpts seeds 20262901-03；τ=.90；1 层 GRU 386,977+arc toy；不训练。
- 写回门：`accept = min(max_softmax(mem_logits), max_softmax(class_logits)) >= .90`；高置信 `full` episode 才追加 `mem_field` 到 `nsml_pages`；低置信 `no_memory` episode 不写。

### 33.2 结果（3 seeds 全过）
| seed | no_memory mem_conf | no_memory accept | count 后 | full mem_conf | full class_conf | full accept | count 后 |
|---|---|---|---|---|---|---|---|
| 20262901 | .2423 | false | 1500 | .9997 | .9996 | true | 1501 |
| 20262902 | .4240 | false | 1500 | .9994 | .9997 | true | 1501 |
| 20262903 | .2470 | false | 1500 | .9990 | .9994 | true | 1501 |

- 低置信不写：no_memory 的 mem_conf < .90，accept=false，count 保持 1500、page0 不变；通过。
- 高置信写回：full 的 mem/class conf 均 ≥.90，argmax 正确，accept=true，count 1500→1501，page1501==`mem_field`、key/value 合法、page0 不变；通过。
- 写后 archive holdout/page0 仍 1.0；state_dict 重载 count=1501、page0/page1501 一致；`passed=true`；报告 `v5_toy_car_gate_results.md`、JSON `v5_toy_car_gate_results.json`。

### 33.3 边界
- 证明写回门在 toy 上可区分高置信 full 与低置信 no_memory：只有 class/mem softmax 都 ≥τ 才追加本地 NSML 页；低置信不写页。
- 阈值 τ 是可调壳层，不是真值验证器；`corrupt` 也可能高置信并写回（softmax 高≠正确）；本测试不宣称置信度=正确性；不是完整 v5/T4/T5/6.8M；不含副脑/外部 NSML/RAG；不发布。

---

## 34. 审后新增：V5 toy car correction / version retention（toy 壳层）

### 34.1 设置
- 预注册 `v5_toy_car_correction_pre_registration.md`；3 local ckpts seeds 20262901-03；1 层 GRU 386,977+arc toy；不训练。
- 取 page0 复制为 corrected 页，把 slot0 的 value 换成新值，追加为 page1500（count 1500→1501）；旧 page0 保留；神经读头 `archive_logits(page,slots)` 按 page+slot 读旧/新页；`eval_archive` 检查旧 page0/holdout；state_dict 重载后复读。

### 34.2 结果（3 seeds 全过）
| seed | old slot0 | new slot0 | 旧 page0 4槽读回 | corrected 4槽读回 | count |
|---|---|---|---|---|---|
| 20262901 | 457 | 458 | [457,463,457,457] | [458,463,457,457] | 1500→1501 |
| 20262902 | 462 | 463 | [462,462,462,454] | [463,462,462,454] | 1500→1501 |
| 20262903 | 453 | 454 | [453,453,453,453] | [454,453,453,453] | 1500→1501 |

- 旧 page0 4槽读回与原值一致；corrected 只有 slot0 变为新值，其余3槽不变；旧页未被覆盖。
- `eval_archive` 旧 page0/holdout 仍 1.0/1.0；state_dict 含 `nsml_pages`/`nsml_count`/`arc_*`，重载后 count=1501、page0/corrected 一致、旧/新值仍可读；`passed=true`；报告 `v5_toy_car_correction_results.md`、JSON `v5_toy_car_correction_results.json`。

### 34.3 边界
- 证明同一台 toy 车的本地 NSML 页可做版本化纠正：新页追加、旧页保留，神经读头按 page+slot 可分别读回旧值和新值；state_dict 重载保留两者。
- 纠正值是测试脚本写入的，不是模型学到的写头/纠错策略；不是完整 T2/T3/NSML 对话模态/6.8M；不含副脑/外部 NSML/RAG；不发布。

---

## 35. 审后新增：V5 factory bootstrap smoke（toy 出厂边界）

### 35.1 设置
- 预注册 `v5_factory_bootstrap_pre_registration.md`；3 local ckpts seeds 20262901-03；1 层 GRU 386,977+arc toy；不训练。
- 从 ckpt 取权重，把 `nsml_pages` 全置 -1、`nsml_count=0`、`mem_field` 清零，保存到 `factory_toy_v5/`；`factory_manifest.json` 只列本体 ckpt + 空 NSML + 本地读头（assistant=none、teacher=none、external_nsml=false、rag=false）；新进程只读该目录。

### 35.2 结果（3 seeds 全过）
- 出厂目录仅 4 个文件（3 ckpt + manifest），无 Qwen/teacher/assistant/外部路径字段。
- 加载后 count=0、pages 全 -1；第一次 `train()` 前向 → count=1、page0 合法（key 0..127 / value 453..468）。
- 高置信输出：mem_conf .9997/.9994/.9990、class_conf .9996/.9997/.9994，argmax 全对。
- page0 神经读头按 page+slot 读回全对；state_dict 重载 count=1、page0 一致、state 含 `nsml_pages`/`nsml_count`/`arc_*`。
- `passed=true`；报告 `v5_factory_bootstrap_results.md`、JSON `v5_factory_bootstrap_results.json`。

### 35.3 边界
- 证明 toy 层“出厂包 = 本体权重 + 空本地 NSML + 本地读头；无副脑/教师/外部 NSML/RAG；第一次开口才写 page0”的边界可跑。
- 仍是 386,977+arc toy，不是 20M 目标；不是完整 T3/T4/T5/出厂前训练/发布包；不发布。

---

## 36. 审后新增：Scale-20M smoke（结构/梯度 smoke，非训练）

### 36.1 设置
- 预注册 `scale20m_smoke_pre_registration.md`；复用 T3U-NSML-R2 结构（4 槽 memory、qkey query、四模态 cue 选段、自监督 pointer、`nsml_pages`/`nsml_count`、`arc_q`/`arc_slot`/`arc_head`）；`N.D=1280`；1 层 GRU；随机初始化；3 个 synthetic episode（A/B/C）做一次 forward+backward；不训练。
- 用户口径：20M 只是最低门槛，不是上限；6.4M/6.8M/20M 都是中间档。

### 36.2 结果
- 参数：total **26,824,878**（base 24,507,553 + arc 2,317,325）；≥20M。
- 构造 0.081s；3 个 episode forward+backward 约 3.81/4.03/4.69s（CPU 6 threads）。
- loss 有限、全部梯度有限；state_dict 含 `nsml_pages`/`nsml_count`/`arc_q`/`arc_slot`/`arc_head`；无外部 NSML/RAG/副脑依赖；`passed=true`；报告 `scale20m_smoke_results.md`、JSON `scale20m_smoke_results.json`。

### 36.3 边界
- 只证明 T3U-NSML-R2 结构在 `N.D=1280` 可构建成 ≥20M 参数模型，并完成一次前向/反向（随机初始化）。
- **未训练**；没有 20M 模型的任何任务能力/记忆能力/真互动证据；不是 20M 模型完成、拼车、出厂前训练或发布包；20M 是下限不是上限；不发布。

---

## 37. 审后新增：Scale-20M DirectML probe（可行性/速度探针，非训练）

### 37.1 设置
- 预注册 `scale20m_dml_pre_registration.md`；本机 torch 2.4.1+cpu + `torch_directml`（AMD Radeon RX 6800 XT）；T3U-NSML-R2 结构（1 层 GRU，d=128/1280）；随机初始化。
- 探测原 `nn.GRU` 在 DML 的可跑性；手写 matmul GRU（DGRU）与 `nn.GRU` 在 CPU 对同一输入比最大差；替换 T3U 的 `gru` 后在 DML 做一次 forward/backward。

### 37.2 结果
- 原 `nn.GRU` 在 DML 失败：fallback `aten::_thnn_fused_gru_cell` 报 `NotImplementedError`（CPU/DML 混用不兼容）。
- DGRU 与 `nn.GRU` 在 CPU 等价（max diff <1e-5）；替换后可跑 DML。
- DML 时间：
  - d=128，471,726 参数：forward 0.45s，backward 1.02s；loss/梯度有限。
  - d=1280，26,824,878 参数：forward 0.47s，backward 2.90s；loss/梯度有限（CPU 约 0.76/4.59s）。
- 4 项检查全 true；`passed=true`；报告 `scale20m_dml_results.md`、JSON `scale20m_dml_results.json`。

### 37.3 边界
- 只证明原 nn.GRU 不能直接在 DML 跑；DGRU 等价且 26.8M T3U 可在 6800XT/DML 上做一次 forward/backward。
- **未训练、无能力/记忆/互动证据**；DML 只是可行性/速度探针，未改主训练脚本；不是 20M 模型完成、拼车、出厂前训练或发布包；20M 是下限不是上限；不发布。

---

## 38. 审后新增：Scale-20M DirectML train-loop smoke（只证明优化器循环可跑）

### 38.1 设置
- 预注册 `scale20m_dml_train_pre_registration.md`；3 seeds 20263201-03；`N.D=1280`；DGRU；26,824,878 参数；T3U-NSML-R2 结构；AMD Radeon RX 6800 XT / DirectML；3 seeds×20 Adam 步；lr=1e-3；不评估能力。

### 38.2 结果
| seed | params | loss step1 | loss step20 | mean step time | slow changed | nsml_count |
|---|---|---|---|---|---|---|
| 20263201 | 26,824,878 | 17.76 | 36.80 | 1.88s | 是 | 20 |
| 20263202 | 26,824,878 | 17.85 | 37.27 | 1.62s | 是 | 20 |
| 20263203 | 26,824,878 | 18.98 | 29.80 | 1.70s | 是 | 20 |

- 3 seeds 均完成 20 步 forward/backward/Adam step；loss/梯度有限；`slow` 确实变化；每 seed `nsml_count=20`；state_dict 含 `nsml_pages`/`nsml_count`/`arc_q`/`arc_slot`/`arc_head`；`passed=true`。
- **loss 未单调下降**（step20 高于 step1，且每步 episode 不同，不能对比学习）；只说明 26.8M T3U + DGRU 在 DML 上能跑优化器循环。
- Adam 在 DML 有 `aten::lerp.Scalar_out` CPU fallback 警告；报告 `scale20m_dml_train_results.md`、JSON `scale20m_dml_train_results.json`。

### 38.3 边界
- **没有训练出能力/记忆/互动**；3 seeds×20 步不是训练完成，loss 也未下降；20M 是下限不是上限；
- DML 上 Adam 有 CPU fallback、训练稳定性未验证；不是 20M 模型完成、拼车、出厂前训练或发布包；不发布。

---

## 39. 审后新增：Scale-20M DML 300-step diagnostic（1 seed；class/pointer 过，memory=0）

### 39.1 设置
- 预注册 `scale20m_dml_train300_pre_registration.md`；1 seed 20263301；`N.D=1280`；DGRU；26,824,878 参数；T3U-NSML-R2 结构；DML（RX 6800 XT）；300 Adam 步；lr=1e-3；不设能力及格线。

### 39.2 结果
- loss step1/150/300：**17.2735 → 11.3346 → 4.7679**；平均步时 1.718s；总 518.2s；loss/梯度有限；`slow` 变化；`nsml_count=300`；state 含 `nsml_pages`/`nsml_count`/`arc_*`；`run_ok=true`。
- 训练后小 eval（phase A，4 模态各 2，共 8 个）：class_acc 四模态全 **1.0**；pointer_acc **1.0**；**mem_acc 0.0**。
- Adam 在 DML 有 `aten::lerp.Scalar_out` CPU fallback 警告；报告 `scale20m_dml_train300_results.md`、JSON `scale20m_dml_train300_results.json`。

### 39.3 边界
- 26.8M 随机初始化在 DML 上 300 步已能学到 class/pointer；**memory 仍 0**，不能算会记忆/会读本子；只 1 seed×300 步，不是完整训练；不是 20M 模型完成、拼车、出厂前训练或发布；20M 是下限不是上限；不发布。

---

## 40. 审后新增：Scale-20M DML 600-step diagnostic（1 seed；key_acc .125，memory=0）

### 40.1 设置与结果
- 预注册 `scale20m_dml_train600_pre_registration.md`；1 seed 20263401；26,824,878 参数；DGRU；DML；600 Adam 步；save checkpoint `scale20m_dml_600.pt`（107,823,402 B）。
- loss step1/150/300/450/600：18.821 → 64.0486 → 13.9798 → 9.18 → 11.1159；mean step 1.652s；总 994.2s；grad 有限；slow 变化；nsml_count=600。
- 小 eval（phase A，4 模态各 2）：class 四模态全 1.0；pointer 1.0；**memory 0.0；key_acc .125；value_acc 1.0**。
- 报告 `scale20m_dml_train600_results.md`、JSON `scale20m_dml_train600_results.json`。

### 40.2 边界
- value 写头已学会，key 写头仍 .125 → memory=0；只 1 seed×600 步；不是完整训练；不是 20M 完成/能力；不发布。

---

## 41. 审后新增：Scale ceiling probe（103M/199M/515M 一步 DML；非训练）

### 41.1 设置
- 预注册 `scale_ceiling_pre_registration.md`；T3U-NSML-R2 + DGRU；AMD Radeon RX 6800 XT / DirectML；d=2560/3584/5800；每个尺寸各在一个新进程中做 1 个 episode 的一步 forward/backward；随机初始化。

### 41.2 结果
| d | params | build(s) | to DML(s) | forward(s) | backward(s) | loss | loss/梯度有限 |
|---|---|---|---|---|---|---|---|
| 2560 | 102,800,558 | 0.79 | 0.32 | 0.67 | 7.70 | 15.5075 | 是 |
| 3584 | 198,970,542 | 1.24 | 0.70 | 0.60 | 8.58 | 14.6503 | 是 |
| 5800 | 514,785,998 | 2.42 | 1.24 | 3.47 | 11.54 | 15.3314 | 是 |

- 3 个尺寸在各自新进程均可跑一步；`passed=true`；报告 `scale_ceiling_results.md`。
- 515M 略高于 500M 上限；只测了一步前向/反向，未测 Adam/长训；同进程连续跑 515M OOM（403,680,000 bytes）→大模型一尺寸一进程。

### 41.3 边界
- 只证明 T3U+ DGRU 在 6800XT 上 103M/199M/515M 可做一步 forward/backward；**未训练、无能力/记忆/互动证据**；不是 500M 训练完成/拼车/出厂；20M 是最低门槛不是上限；不发布。

---

## 42. 审后新增：20M key-head diagnostic（key .125→.5，memory 仍 0）

### 42.1 设置
- 预注册 `scale20m_keyhead_pre_registration.md`；从 `scale20m_dml_600.pt` 续；冻结除 `key_head` 外全部参数；key_head 163,968 参数；200 Adam 步；DML（RX 6800 XT）；phase A 8 episode 小 eval。

### 42.2 结果
- before → after：class 四模态 1.0→1.0；pointer 1.0→1.0；value 1.0→1.0；**key_acc 0.125→0.5**；**memory 0→0**。
- key_loss step1/100/200：4.0693 / 3.8253 / 4.5768；200 步 49.0s；只保存 key_head `scale20m_keyhead.pt`（657,422 B）；`run_ok=true`；报告 `scale20m_keyhead_results.md`、JSON `scale20m_keyhead_results.json`。

### 42.3 边界
- 只训 key_head 200 步能把 key_acc 拉到 .5，说明 key 写头确实可学；但 key_acc 只到 .5、memory 仍 0，不是修好；只训 key_head 不动骨干不够；不是完整训练/20M 完成/能力/出厂；不发布。

---

## 43. 审后新增：20M key-head 2（只训 key_head 800 步；key 到 1.0，memory 仍 0）

- 预注册 `scale20m_keyhead2_pre_registration.md`；从 `scale20m_keyhead.pt` 续；冻结除 key_head 外全部参数；800 步；DML。
- eval step 1/200/400/800：key_acc **.5 → .625 → .625 → 1.0**；memory **全程 0.0**；value 1.0、class/pointer 1.0；key_loss 2.2973→0.9665；204.2s；只保存 `scale20m_keyhead2.pt`（657,428 B）；报告 `scale20m_keyhead2_results.md`。
- 判读：key 写头能学到 1.0；但 memory 仍 0 → key 写头不是唯一瓶颈；不是 20M 完成/能力；不发布。

---

## 44. 审后新增：20M memory fix probe（keyhead2 后全参 200 步；不稳）

- 预注册 `scale20m_memfix_pre_registration.md`；从 600 ckpt + keyhead2 续；全参数 200 Adam 步；DML。
- before：class 四模态 1.0、pointer 1.0、value 1.0、key 1.0、memory 0.0。
- step1 loss 3.9073、memory 0.5；step100 loss 1.473、memory 0.0；step200 **loss 85.6688**，class **0.5/1/0/1**、pointer .75、memory 0.0、key .875、value 1.0。
- 326.5s；`nsml_count=800`；报告 `scale20m_memfix_results.md`。判读：全参续训不稳（本轮无 grad clip，原 T3U 128 基线有 clip 1.0），memory 仍未修好；先稳定训练再放大；不是 20M 完成/能力；不发布。

---

## 45. 审后新增：术语与设计口径（2026-12-24 用户定义；design definitions，未验证）

> 本节按用户 2026-12-24 口径补录；不改变任何已有实验数值、裁定或结论，未经甲/乙复审，不发布、不投稿。
> 本节是**定义/交付口径**，不是实验结果；标为“设计级/未实现”的，不得当作小家伙已有能力。

### 45.1 专名与设计口径

- **相元（Phasatom，缩写 phm，中文小名 梵姆子）**：用户 2026-12-24 收紧定义：**相元是不可再分割的基本定理、基本法则、基本规律、基本规则**；数字/算符这种最小按键属于原子，但整条复合规则、课程条目、整篇知识、案例不能冒充相元。相元在**出厂权重**层，不进 NSML 本子；本子装阅历/作品。
  - 词源：由古希腊语 φάσις（phásis，显现/相/phase）与 ἄτομον（átomon，不可分点/原子）合成；是造词，非词典词；中文小名“梵姆子”。
  - 早期扩展口径（2026-12-23）：相元也指“万物万事的原始态/原始相”（“词元认世界，相元生万象”）；模态中的乐理、构图、透视、镜头语言、叙事、语法等也在相元层。该扩展是设计口径；当前 toy 验证只落在“不可再分规则”的收紧定义上，未验证“万相”全量。
  - 用户 2026-12-24 补一句：**token 是拿来说的，梵姆子是拿来用的**。词元（token）是对世界的指称/描述，拿来交流；梵姆子（相元）是能直接上场运算/生成的基本规则，拿来用；两者不是同义换皮。
  - **工作定义式（用户 2026-12-24 写法，读作流程，不是数学除法）**：
    `PHM = (感知 + 接触 + 反馈) / 总结 | 真实规律规则的场`
    即：在具有真实规律规则的场中，由 `(感知_t, 接触_t, 反馈_t)` 的轨迹经慢循环总结得到候选规律；候选规律不是已验证相元。
  - **相元可得性（用户 2026-12-24 给出，训练依赖）**：相对于某个观察者/智能体，在规则场 \(\mathcal{F}_{\mathcal{R}}\) 中存在一个**可观测、可接触、可反馈、可反事实重放**的交互截面，使它能够把该场的最小规则核压缩出来、写进记忆/权重，并用于组合与验证。这是 2.1 相元定义的**训练条件**，不是替换定义；按模态拆课程项目规则场时，每个课程项目都必须提供这样的交互截面；只有 feed/标签/描述不构成相元训练。
  - **当前证据**：`unified_token_field_v0/` 的 RealRuleField 与规则归纳 toy 得到 8 条候选规则；详见 `unified_token_field_v0/paper_xiangyuan_definition_learning_v0.md`。手写像素感知、符号归纳；没有训练神经慢循环，没有 L1，**不叫已验证相元**。
- **学习闭环四句诀**：**小底座·学通相元；大记忆·装够世面；组合生成·由一通推百通；验证闭环·保证不是胡通**。一句话：**一通百通——相元成网、知识成面、组合成路、验证成真**。设计口径，未证明。
- **教程三把尺子**：① 原理不选资讯；② 权威、可查、可授权；③ 分层配比：原理课 / 工具书 / 作品 / 考题。设计口径。
- **壳子论（壳子第一性）**：参数量 = 先造壳子（宽度/层数/架构），**训练不改尺寸**；数据是教材不是货；喂大的是本子，不是脑子。设计口径。
- **从头走 ≠ 白手起家**：换车，但带着行李（NSML 本体、R·Earl 经验、踩过的坑、验收规矩、名字/格式）；扔掉的只是静态大模型那套假设。设计口径。
- **只发参考答案**：砍掉多用户 API 隔离、世界图书馆托管、生态推广等非核心活；我们只发**图纸 + 证据 + 格式 + 规范**，社区自己造/自己训。发布策略，不是实验结果；本稿不发布。
- **干净出厂包（四件套）**：本体（一份文件：权重 + 代码）｜自己的本地 NSML 库｜面板｜手（能伸出工作目录）+ 刹车（防失误）；目录要干净。**当前设计级/未实现**。
- **面板门槛**：面板是它自己的工作台（不是本体）；**参数 ≥ 20M 且真的能简单互动**才用对话窗；现在只是规则查数据的看板。**当前未达到**。
- **副脑不进出厂**：大模型只是副脑/助理；小家伙是主，不接受被接进大模型当插件；社区想加什么副脑都行，我们不配。设计口径。
- **论文 = 交卷**：一题一答、封笔落款（签名/血统）；不是研究报告。设计口径。
- **小家伙NSML**：小家伙原生 NSML 模态的原生绑定形态；不是通用 NSML/外挂 RAG/别人的库；当前代码 `nsml_pages`/`arc_*` 只是原型页表/读头，不是完整形态。设计口径 + toy 原型。

### 45.2 最小闭环 / 可提交论文判据（用户 2026-12-24 口径）

用户定义：**① 凡他提到过的，都写进论文；② 凡论文里写了的，小家伙身上都能找到（有对应产物/文件）；两条成立即算最小闭环，可以判“能提交论文”。**
**相元只是带验证的一个件，不是论文主线；我们只教参考答案。**

按此判据的当前对账（不冒充已闭环）：

| 项 | 论文 | 小家伙对应产物 / 状态 |
|---|---|---|
| 相元 / Phasatom / 梵姆子 | 本节 45.1 + 工作稿 | `unified_token_field_v0/paper_xiangyuan_definition_learning_v0.md`；`real_rule_summary_v0.py`、`real_rule_coverage_auto_v0.py`；8 条候选规则；**toy/符号，未验证相元** |
| 统一 token 场 | 本稿 §2、§3 + 本节 | `unified_token_field_v0/field.py`、`rule_field_bridge_v2.py`、`rule_field_trajectory_v0.py`；单场 toy（176/542 tokens）；**非全模态、非 L1** |
| 快/慢循环、动态权重 | 本稿 §3.4、§6 + 本节 | `field_online_state_v0.py`、`field_hier_slow_ema_v0.py`、`field_hier_slow_ema_stable_v0.py`；`state_dict` 机制 smoke；**无慢训练/无权重固化，slow stable rank 约 1–2** |
| 只发参考答案 | 本节 45.1 | 发布策略口径；**未发布**（无 DOI/无投稿/无评论），没有把它当实验产物 |
| 干净出厂包四件套 | 本稿 §3/§5 + 本节 | `_coop/装车条件-20261223.md` 检查表；**未实现**（无本体包/本地库/真面板/手+刹车） |
| 面板门槛 | 本稿 §5/§9 + 本节 | 现有看板/规则查数据；**未达到 ≥20M + 真互动对话窗** |
| 副脑不进出厂 | 本稿 §9/§13 + 本节 | 设计口径；**未做独立副脑/出厂边界实现** |
| 论文=交卷、四句诀、三把尺子、壳子论、从头走 | 本节 45.1 | 设计口径；**未作为实验结果**，部分仅有 `_coop` 口径文件 |

**结论（按用户判据，不吹）**：
- 第①条：本次补录后，用户明确提到的这批术语/口径已进入本文；是否还有遗漏仍需逐词核对（`_coop/重定义清单-20261223.md` 可作清单）。
- 第②条：核心 toy 研究链（RealRuleField、候选规则、统一场桥、快慢状态）有对应产物；但**干净出厂包、面板门槛、副脑不进出厂等设计级项在小家伙身上尚未实现**。
- 因此**现在不能判“最小闭环/可提交论文”成立**；不发布、不投稿、不宣称已签/完整 DUMM。

### 45.3 相元候选与统一场 toy 进展（不改变本文主结论）

> **口径清洗（2026-12-24，用户纠偏）**：本节 L1 field read/write、跨模态 token readout、事件读出、shared-head、slow ΔW/长剪等均为 **token/readout/retrieval toy**，不是“场里从感知+接触+反馈学出相元”，不是 L1，不是 v5 统一场主干；只保留为 toy 与负结果。静态相元与后天相元无处可写见 §45.4。

- **RealRuleField v0**：确定性物理小场（重块推不动、轻块可推、挡/支撑/下落、块数守恒）；raw RGB `[48,40,3]`；接触反馈来自世界事件，不用奖励表。
- **慢循环规则归纳 v0**：8 条候选规则（push 4、fall 4：root=floor/agent/none + `support_removed_by_push`）；留出 push 327 条 1.0、非 push fall 2546 条 1.0、6 个干预命中。**手写像素分割 + 符号归纳，不是神经网络，也不是相元**。
- **统一 token 场桥**：候选规则 56 个符号 token；图像 120 个 k-means patch token；同场 176 tokens；FieldModel forward、场/S state_dict 往返验证；另做 542-token 轨迹场（图像 + 动作 + 反馈 + 规则符号）。
- **跨模态 token readout toy（不是场里学相元）**（`crossmodal_field_add_v0.py`，3 seeds）：一个 flat field 放 4 个图像 patch token + 1 个数学 digit token，训练静态 FieldModel 输出 `(digit + math) % 10`；full 均值 0.862，no_image 0.091、no_math 0.081、wrong_image 0.095；**这只证明 token 化后同场能学映射，未从感知+接触+反馈中学出规则/相元**；不当作相元或统一场主线进展。
- **raw-field contact v0（未走词表；仍不是相元）**（`raw_field_contact_v0.py`，3 seeds）：原始 RGB `[48,40,3]` + 动作 token 进一个连续场，Conv patch encoder → attention → 10 世界事件；测试 240 均衡 OOD，full 均值 **0.382**（no_image .200、no_action .144）；没有 k-means token、没有候选规则符号、没有手写规则；但只是 raw-field event 分类，无慢循环、未学出不可再分规则；负结果保留。v1 加大到 1200 场景/60 epoch 后 full 为 .400/.804/.363、均值 **0.522**，seed 方差大；no_image .200、no_action .228；仍不是相元。v2（3 conv + 位置，63,499 参数）full 为 .850/.962/.892、均值 **0.901**，no_image .133，但 no_action 仍达 **0.871**——动作几乎无贡献，模型主要靠图像分类；不是接触规则，也不是相元。
- **music octave rule field v0（不是相元）**（`music_octave_field_v0.py`，3 seeds）：不喂 token 词表，原始正弦波形（8kHz，0.2s）进共享 Conv1d 音频场，判断两音是否八度等价（f2/f1∈{0.5,1,2}）；测试 f1∈[55,880]Hz（训练 110–440）：full 均值 **0.710**，zero_audio .510、shuffled-second-tone .491（chance≈.5）；只证明一条原生音乐规则可学到高于 chance 的部分信号，不是音乐规则全学、不是 L1/相元。v1（1600 训练对/80 epoch + |ea-eb|/ea*eb 比较特征）full 为 .845/.868/.860、均值 **0.858**；zero_audio .530、shuffled-second-tone .473；仍只覆盖八度等价一条规则，无慢循环/写回，不是相元。
- **事件读出 toy**：均衡 10 事件 OOD 240 场；层级 base/fall + 动作 + 一对一 base 投票；联合 OOD `0.950`（独立 fall 头三个 seed 均 1.0）；base 5 类 OO 多种子 0.950/0.954/0.933，均值 `0.946 ± 0.009`；但把 10 个 pair 头 + fall 头塞进**同一个共享 FieldModel/attention** 时崩溃（base 0.054、fall 0.583、joint 0.054）；仅把 attention 拆开、仍共享 FieldModel 也只有 base 0.525 / fall 0.796 / joint 0.408——当前结果依赖独立头/独立模型，共享编码器本身也有任务干扰；分段训练（先 base 头、冻结后再 fall 头）也只有 base 0.417 / fall 0.558 / joint 0.258；共享场 + 每任务 ReLU 适配器（3 seeds）均值 base 0.814 / fall 0.842 / joint 0.690，仍低于独立模型 .95，且 fall 随 seed 0.604–0.983 波动；共享 FieldModel + base/fall 两任务各自 attention（3 seeds）均值 base 0.854 / fall 1.000 / joint 0.854，说明 11 头崩溃更多来自任务头数量/竞争而非共享场本身；两任务池化向量写 slow 的 seed-32 toy 为 base 0.838 / fall 1.000 / joint 0.838，slow 有效秩 12.17 / stable 1.55；写回高置信事件 token（215/240 条）前后读出完全相同（base .863 / fall 1.0 / event .863），说明当前 attention 不使用写回 token；attention 诊断中写回后末 token 权重仅 base 0.00284 / fall 0.00022（序列均值≈0.00562），预测改变 0；高置信（202/240）写回 slow 状态后 slow 范数 0→0.400、有效秩 17.77 / stable 1.25，但写回后 OOD 读出未测；slow 当检索度量时 raw cosine kNN event 0.821 而 slow 双线性仅 0.200（stable rank 1.03），不能当检索度量；慢状态 ΔW（rank 16）可把 slow 检索从 0.200 拉到 0.613、stable rank 1.04→1.81，仍低于 raw 0.658；rank 64 ΔW 三个 seed 为 0.767 / 0.792 / 0.808，均值 **0.789**，均高于对应 raw（均值 0.707）；长剪 3 seeds 均值：25% 0.788、50% 0.768、75% 0.704、90% 0.525、95% 0.456；50% 基本无损失，75% 接近 raw 均值 0.707，90% 起明显掉；但 ΔW 是低秩监督对比训练，不是完整慢循环；这是 240 条小任务，不是相元/L1。
- **L1 token-field read/write toy v8**（toy，3 seeds，passed=true）：v5 只训 N=4、N=6 .55；v6 变长 {2,4,6} 后 N=6 .995，但探索 N=8/10 仅 .625/.513；v8 训练 N={2,4,6,8,10} 后 N=6 .930、N=8 .860/.857、N=10 .728/.732，探索 N=12 .503/.500；writeback field/state_dict reload exact；v7（N=2/4/6）与 v9（N=2/4/6/8/10）关闭 fast/slow 后分别仍 1.0，v9 的 N=8 达 .957、N=10 .832，反而高于 v8；动态突触在这套 toy 无可见收益、甚至略损；v10 可训 slow ΔW（48×48 mem_delta，fast/slow=0）N=8 .872/.870、N=10 .737/.735，略高于 v8 的 Hebbian 但仍低于 v9 关闭慢状态（.957/.832）；v11 训练 N={2,4,6,8,10,12}（fast/slow=0）后 N=6 .995、N=8 .982/.978、N=10 .925、N=12 .735/.750，探索 N=14≈.593；v12 把 key/value 池扩到 235 原子（未含后来 ext3；当前表 245；仍 N=2..12 训练、fast/slow=0）：N=2/4≈1.0、N=6 .987/.983、N=8 .913/.918、N=10 .787/.782、N=12 .635/.633，探索 N=14≈.498/.502，passed=true；仍是 toy，不是 L1 学习、不是统一场主干、不是相元。
- **慢状态 toy**：在线 EMA 协方差白化 + fast/slow + replay + 长剪；`state_dict` 往返一致；slow stable rank 仍约 1–2，没有慢训练/权重固化。
- **保留的负结果**：颜色/位置 5×5 沙盒 RL 全退化；固定布局 1.0 是模式记忆；单头多类 0.633 是竞争；写回 feedback token 未改变下一次读出（0.95→0.95，0 改变）；RGB/融合/多分支未稳定超过灰度；多种子事件 acc 0.575±0.103；等。
- **边界**：上述 work 不改变本文 T2/T3/T4/T5 的裁定；没有 6.8M/20M 全链完成，没有多模态原生，没有完整 L1；不发布。

### 45.4 未解矛盾：冻结的静态相元，与后天总结出的相元无处可写（用户 2026-12-24 指出）

**这是架构级未解瓶颈，不是普通工程问题；本稿明确记录，不假装已解决。**

- **口径一**：相元是不可再分割的基本定理/法则/规律/规则，放在**出厂权重**里；NSML 本子装阅历/作品，**相元不进 NSML**。
- **口径二**：当前训练学到的相元/规律是**冻结的静态权重**；推理时权重不更新。
- **矛盾**：慢循环/回放会从新经验中总结出候选相元；但候选相元**写不进冻结的静态权重**；按“相元不进 NSML”的定义，正式相元不能存进 NSML 本子。结果，后天总结出来的**正式相元没有合法的存放处**：它只能作为经验/作品/候选记录留在 NSML 或外部账本里，却不能变成“相元”。
- **候选存放补充（用户 2026-12-24 提问）**：新学会的**候选相元**可以临时以**非 token 形式**（连续向量 / 规则增量 / 低秩规则图，不是词表 ID）存入小家伙 NSML 的**候选相元页**，并带 provenance、confidence、version、验证状态；这只是候选层，不是正式相元，也不能自动晋升进冻结权重。候选页是慢循环的暂存/验证入口，**不解决**“正式相元出厂静态固化、NSML 不装正式相元”的矛盾。
- **推论**：v5 的“慢循环固化/ΔW/长剪”与“相元在权重、NSML 不装相元”之间没有闭合。若把可写的慢权重算作相元，就打破“相元出厂冻结”；若把它算作经验，就不是相元。当前所有 toy 结果（包括 L1 场 read/write、slow ΔW、writeback）都没有解决这个定义层缺口。
- **未验证的探索方向（不是答案）**：可写慢权重/快慢分层、元学习/超网络、把“候选相元”与“已固化相元”分层并重新定义读法；这些都需要用户重新拍板“后天相元是否允许存在、存在哪里”，当前未做。
- **对论文结论的影响**：本稿不宣称学会了相元、不宣称 L1/AGI；最小闭环判据第②条仍不成立；这个矛盾不会因 toy 指标而消失。

### 45.5 训练侧规则场的现实约束：全模态模型，分课程项目规则场并行训练（用户 2026-12-24 拍板）

> 用户原话：“小家伙是全模态的，但是我们目前没有能力给他一个全模态规则场，我们只能每种模态划分课程项目，按课程项目建规则场，并行训练，就这么办。”

**这是设计决策，不是已验证能力：**

- **模型侧**：小家伙仍是**一个全模态模型**：一个统一 token 场/NSML 模态、一个共享主干；**不**按模态另建独立模型、独立库或独立页表。
- **训练侧**：目前没有能力构建覆盖全部模态的单一“全模态规则场”，所以按**模态划分课程项目**（语言文字、数学/逻辑、图片/图形、音乐、视频、编程等）；**每个课程项目各自建自己的规则场**，再**并行训练**。
- **并行对象**：并行的是**同一模型上的多个课程项目规则场/数据流**，不是多个小家伙；共享模型与 NSML 模态。
- **验收**：每个课程项目分别设原生单位、规则、留出集和干预验收；未通过的项目不得冒充已学会；并行训练要处理项目间梯度冲突/遗忘（loss 配比、回放等，具体未验证）。
- **边界**：这条决策**不解除 §45.4 的静态/后天相元存放处矛盾**，也不把“全模态规则场”假装已建成；全模态规则场当前没有能力建。
- **与 §45.1 相元定义的关系（关键）**：本决策**不改变相元定义**——相元仍是不可再分割的基本定理/法则/规律/规则，在出厂静态权重里，不进 NSML 本子；**出厂前训练仍必须学相元**。按模态拆课程项目规则场只是**训练组织方式**：因为目前没有能力构造覆盖全部模态的单一全模态规则场；**不是**把课程条目/整篇知识/案例当相元。每个课程项目仍要把课程拆到不可再分相元；跨模态共有规则/统一规则场仍未建成。**限制在规则场的构建侧，不是模型只做单模态。**
- **与 §45.1 相元可得性的关系**：每个课程项目规则场必须提供 §45.1 的交互截面——**可观测、可接触、可反馈、可反事实重放**，并把最小规则核写进权重；只有 feed/标签/文字描述不算相元训练。
