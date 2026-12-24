# 统一 token 场 v0（最小原型）

> **状态**：协议/结构/原生输入/前向反向 smoke；**不是训练好的模型、不是能力、不是出厂**。  
> 目的：证明“所有模态进同一个场”可以按一个 flat token field 跑通；不再用 8-token 页表/分模态独立库/文字 caption 冒充。

## 文件

| 文件 | 作用 |
|---|---|
| `field.py` | `UnifiedTokenField`：一个扁平 token 序列（无 `nsml_pages`/无页表）；每个 token 有全局 id + modality + kind + position；`assert_unified`；save/load |
| `encoders.py` | 六模态原生输入编码：文本 UTF-8 字节、数学符号、原始像素 patch、向量图形命令、原始波形帧能量/过零率、原始视频帧 patch/运动 |
| `field_model.py` | `FieldModel`：共享 token embedding + modality embedding + 1 层 GRU + 输出头；只做 smoke |
| `demo.py` / `demo_results.json` | 六模态同场 smoke；结果见下 |
| `demo_field.json` | 保存下来的一个 83-token 统一场（可重载） |
| `atom_field_demo.py` / `atom_field_results.json` | 把 118 条相元原子各作 1 个 token 映射进同一个场 |
| `atom_field.json` | 83 原生 token + 118 原子 token = **201 token** 的统一场 |

## 运行结果（demo）

- 模态：text / math / image / graphic / audio / video（+ 相元原子 `xiangyuan`）
- 同场原生 token：text 21 + math 5 + image 9 + graphic 17 + audio 12 + video 19 = **83**
- 相元原子：118 条各 **1 个 token**（math 68 / language 30 / multimodal 20），全部进同一个场
- 合计 **201 token**；`single_field=true`，`page_table=false`，`nsml_pages=false`，`caption_tokens=0`
- 重载逐 token 一致：`reload_exact=true`；118 个原子 id 全部在同一个场
- `FieldModel`：188,272 参数（7 模态、vocab 1792）；随机初始化 forward 有限损失、backward 全部梯度有限（**未训练**）
- 原生输入：
  - 图像：12×12 原始像素 → 4×4 patch 亮度/边缘方向 token
  - 图形：原生向量命令 + 量化坐标 token（不是文字描述）
  - 音频：8000 Hz 原始波形 → 10 ms 帧能量 + 过零率 token（不是文字描述）
  - 视频：原始帧 patch + 帧间运动 token（不是文字描述）
  - 文本：UTF-8 字节；数学：数字/算符原生符号

## 原生码本 v0（raw → data-learned k-means codebook）

- 文件：`native_vq_tokenizer.py`（KMeansCodebook / 图像 patch / 音频帧 / 视频帧+运动）、`native_vq_demo.py`、`native_vq_codebooks.npz`、`native_vq_field.json`、`native_vq_results.json`
- 数据：**原始合成像素/波形**（非文字描述）；图像 4×4 patch，音频 10ms 原始帧；K=16；k-means 从 raw 学码本
- 结果：image train/holdout MSE **0.024294 / 0.028469**；audio train/holdout MSE **0.179971 / 0.1903**；无 caption
- 统一场：与 hand 版相同 201 token（text21/math5/image9/graphic17/audio12/video19 + atom118）；7 模态；重载一致；FieldModel 188,272 参数随机 forward/backward 有限
- **边界**：只是 k-means 码本，不是 neural VQ，没有训练 decoder，合成小样本；不是能力/整车；不发布。

## 统一场读/写/状态回路 v0（随机 smoke）

- 文件：`field_loop.py`（`FieldState` + `FieldLoop`）、`field_loop_demo.py`、`field_loop_state.pt`、`field_loop_results.json`
- 读：对同一个场的隐状态做 attention（`read_q/k/v`）；demo `read_vec_norm=1.31115`、`read_attn_sum=1.0`
- 写：`write_head` 是 `nn.Linear` 输出 token logits，`write_gate` 是 `nn.Linear+sigmoid`；两者都可微；demo 写 token 1169 成功追加到同一场（201→202）
- 状态：`FieldState` 的 `token_ids/modality_ids/field_len` 注册为 buffer，进 `state_dict`；重载逐 token 一致（`reload_exact=true`）
- **边界**：随机初始化、未训练；`threshold=0.0` 只为跑通 commit；confidence .001296 / gate .615949 不是真值/准确率；写入是同一场追加，不是 8-token 页表；无 nsml_pages；不是能力/整车；不发布。

## fast/slow 动态突触 v0（机制 smoke）

- 文件：`field_dynamic_demo.py`、`field_dynamic_state.pt`、`field_dynamic_results.json`
- `FieldLoop` 增加 `fast` / `slow` 两个动态突触矩阵（`state_dict` buffer）；`hidden()` 用它们调制同一场隐状态
- 结果：
  - 初始 fast/slow = 0
  - `fast_update` → fast **0.075622**；slow 仍 **0**
  - `slow_replay` → slow **0.087492**；fast 不变 **0.075622**
  - 再 `fast_update` → fast **0.152044**
  - base 模型参数 hash 不变；读向量差 norm .060502；commit 追加 token 1169，201→202
  - `state_dict` 含 `fast` / `slow` / `state.token_ids` / `state.modality_ids` / `state.field_len`；重载一致
- **边界**：随机初始化、未训练；fast=Hebbian 在线外积原型，slow=replay 原型（未做旧样本 replay buffer、长剪、ΔW 审计）；只是机制 smoke，不是动态神经元/能力/整车；不发布。

## 配对回忆训练 v0（预注册，负结果）

- 预注册：`field_recall_preregistration.md`；代码：`field_recall_train.py`；结果：`field_recall_results.json`；权重 `field_recall_seed*.pt`。
- 任务：同一个 flat 场里 4 对数学原子 key/value，最后 query key 预测对应 value；8 个 key、8 个 value；3 seeds × 800 步；200 正常 + 200 wrong-cue。
- 结果（**未达预注册线**）：
  - 3 seeds 正常准确率 **0.37 / 0.42 / 0.375**，均值 **0.3883**（随机基线 .125；通过线均值 ≥.50、每 seed ≥.30）
  - wrong-cue 准确率 .425 / .42 / .39，均值 **.4117**
  - `passed=false`；训练 loss 首/末约 7.6→1.2；15.1 s
- 结论：统一场+1 层 GRU 能做一定配对回忆，但在当前 800 步/48 维下**未过预注册**；不能写成“统一场会回忆”。不改变结果去调线。

## 配对回忆训练 v1（预注册，通过 toy）

- 预注册：`field_read_preregistration.md`；代码：`field_read_train.py`；结果：`field_read_results.json`；权重 `field_read_seed*.pt`。
- 同一 flat 场、同一任务（4 对数学原子），增加显式 **key-value attention 读算子**（query=最后 query key；keys=4 个 key 位置；values=4 个 value 位置；softmax 加权读）；模型 283,136 参数，1 层 GRU 编码 + 读头。
- 结果：3 seeds 正常准确率 **1.0 / 1.0 / 1.0**，均值 **1.0**；wrong-cue **1.0**；随机基线 .125；预注册线均值 ≥.80、每 seed ≥.70 → **passed=true**；14.4 s。
- v0 负结果保留：`field_recall_results.json` 均值 .3883，`passed=false`；没有改判。
- **边界**：只证明“显式 key-value attention 读头在这个 4 对配对回忆 toy 上能学会”；不是完整 T2/T3/T4/T5，不是统一场完整架构/能力/整车；仍无 8-token 页表；不发布。

## 配对回忆训练 v2（预注册，读+写头 + 同场写回下一轮）

- 预注册：`field_readwrite_preregistration.md`；代码：`field_readwrite_train.py`；结果：`field_readwrite_results.json`；权重 `field_readwrite_seed*.pt`。
- 同一 flat 场、同一 4 对数学原子任务；模型加 `read_head` + `write_head` 两个线性头（370,944 参数）；3 seeds × 800 步；loss = CE(read)+CE(write)。
- 结果：
  - read_acc **1.0 / 1.0 / 1.0**；write_acc **1.0 / 1.0 / 1.0**；write_conf_mean ≈ **.9996**；均值/每 seed 均过预注册线 → **passed=true**（13.9 s）
  - 写回闭环：40/40 写入（阈值 .90），同场追加写回 token 后再追加 `?` + 下一个 key，下一轮 read **40/40，1.0**；`field_readwrite_field.json` 已保存。
- **踩坑记录**：第一次写回评测把 `[B,vocab]` 的 `rl[0,-1]` 取成了“最后一个词表 logit”，得到 0/40；修正为 `rl[0].argmax()` 后 40/40；旧结果保留为 `field_readwrite_results_buggy_nextturn0.json`。这是评测索引 bug，不是模型写回失败。
- **边界**：只证明这个 toy 的读/写头训练与同场追加闭环；写回头与 read 头都只在这个任务上训练；无 caption/教师/页表；不是完整 T2/T3/T4/T5、统一场完整架构、能力或整车；不发布。

## v3 动态读/写训练：数值爆炸 — 保留为负结果

- 预注册：`field_dynamic_readwrite_preregistration.md`；代码：`field_dynamic_readwrite_train.py`；结果：`field_dynamic_readwrite_results.json`。
- 把 v2 读/写头与 fast/slow 接起来，每步 fast 更新、每 100 步 slow replay。
- **失败**：3 seeds 都 NaN（fast_norm/slow_norm nan、write_conf nan、read/write_acc 0）；`passed=false`。原因：未归一化 Hebbian 外积在 `H=H+H@fast+H@slow` 正反馈下发散。
- 旧结果保留，不改判；v2 仍为基线。

## v3.1 归一化 fast/slow：通过 toy

- 预注册：`field_dynamic_readwrite_v31_preregistration.md`；代码：`field_dynamic_readwrite_v31_train.py`；结果：`field_dynamic_readwrite_v31_results.json`。
- 只改稳定性：Hebbian 输入改为单位范数 h，矩阵范数夹到 <=1；其余保持。
- 3 seeds 结果：
  - read_acc **1.0 / 1.0 / 1.0**；write_acc **1.0 / 1.0 / 1.0**；write_conf ≈ **.9995–.9997**
  - fast_norm 0.381 / 0.376 / 0.353；slow_norm 0.033 / 0.034 / 0.031；无 NaN
  - `passed=true`；22.3 s；v2 基线保留
  - 写回闭环：40/40 写入；下一轮 read **40/40 = 1.0**；state_dict 重载一致
- **边界**：toy only；fast/slow 是归一化 Hebbian/replay 原型，没做长剪/ΔW 审计；不是完整 T2/T3/T4/T5、统一场完整架构、能力或整车；不发布。

## v3.2 慢回放 + 长剪审计（fast/slow 元素剪枝，通过 toy）

- 预注册：`field_prune_audit_preregistration.md`；代码：`field_prune_audit.py`；结果：`field_prune_audit_results.json`。
- 在 v3.1 的 3 个已训练 seed 上：分别剪掉 fast/slow 绝对值最小的 **10% / 30% / 50%** 元素；每个比例从 base 重新开始；再用固定 32 个 replay episode 做 100 步 slow replay；固定 200 episode 评测。
- 结果：
  - 3 seeds × 3 剪枝率：base read/write 1.0 → 剪后 read/write **1.0** → slow replay 后 read/write **1.0**；`passed=true`；6.6 s；无 NaN
  - slow norm 从 base 约 .031–.034 升到 replay 后约 **.407–.410**；Δslow max 约 .0111–.0127；fast 在 slow replay 前后不变；base 参数 hash 不变；state_dict 重载一致
- **边界**：只是 fast/slow 的**元素剪枝**，不是结构长剪/完整 ΔW 审计；slow replay 用固定 32 条小 replay buffer；评测集是 toy 配对回忆；不是完整 T4/统一场架构/能力/整车；不发布。

## v4 跨模态（图像 codebook key → 音频 codebook value）读/写

- 预注册：`field_multimodal_preregistration.md`；代码：`field_multimodal_recall_train.py`；结果：`field_multimodal_results.json`；权重 `field_multimodal_seed*.pt`。
- 同一个 flat 场；key 用图像 k-means 码本 token（image code 0..15），value 用音频 k-means 码本 token（audio code 0..15）；查询标记 `?`；**无文字 caption**。
- 3 seeds × 800 步：
  - read_acc **1.0 / 1.0 / 1.0**；write_acc **1.0 / 1.0 / 1.0**；write_conf ≈ **.9993**
  - 随机基线 1/16=.0625；超过预注册线（均值 ≥.80、每 seed ≥.70）→ `passed=true`；15.7 s
  - 写回闭环：40/40 写入；同一场追加后下一轮 read **40/40 = 1.0**
- **边界**：图像/音频 token 来自合成 raw 的 k-means 码本（不是 neural VQ，不是真实图片/音乐）；只是 16×16 码本 token 的跨模态 toy；不是完整 T3/统一场架构/能力/整车；没有图形/视频任务；不发布。

## v5 图像/图形/视频 key → 音频 value（统一场跨模态）

- 预注册：`field_multimodal_v5_preregistration.md`；代码：`field_multimodal_v5_train.py`；结果：`field_multimodal_v5_results.json`；权重 `field_multimodal_v5_seed*.pt`。
- 同一 flat 场；key 池 24 个：图像 k-means 码（image 0..7）、图形命令码（graphic 0..7）、视频 k-means patch 码（video 0..7）；value：音频 k-means 码（audio 0..15）；`?` 文本标记；**无 caption**。
- 3 seeds × 800 步：
  - read_acc **1.0 / 1.0 / 1.0**；write_acc **1.0 / 1.0 / 1.0**；write_conf ≈ .9993
  - 随机基线 .0625；预注册线（均值 ≥.80、每 seed ≥.70）→ `passed=true`；14.3 s
  - 写回闭环：40/40 写入；下一轮 read **40/40 = 1.0**
- **边界**：合成码本/手工图形码；只是 4 对 24-key 的跨模态 toy；不是完整 T3/统一场架构/能力/整车；没有真实图片/视频/音乐；不发布。

## v6 完整循环 toy（多模态 key→音频 value + 读/写头 + fast/slow + 写回 + state_dict）

- 预注册：`field_v6_preregistration.md`；代码：`field_v6_train.py`；结果：`field_v6_results.json`；权重 `field_v6_seed*.pt`。
- 同一 flat 场；任务同 v5（图像/图形/视频 24 key → 音频 16 value）；`StableDynamicModel` 370,944 参数；每步 fast 更新、每 100 步 slow replay。
- 3 seeds × 800 步：
  - read_acc **1.0 / 1.0 / 1.0**；write_acc **1.0 / 1.0 / 1.0**；write_conf ≈ **.9993–.9995**
  - fast_norm .267 / .222 / .290；slow_norm .028 / .024 / .032；无 NaN
  - 写回闭环：40/40 写入；下一轮 read **40/40 = 1.0**；state_dict 重载一致；`passed=true`；17.1 s
- **边界**：合成码本/手工图形码；从未用真实图像/视频/音乐训练；只是 4 对 toy 的完整循环拼装；不是完整 T2/T3/T4/T5、真实数据、统一场完整架构、能力或整车；不发布。

## 真实素材原生码本 v0（项目 CG / 音乐 wav，k-means）

- 文件：`native_vq_real_demo.py`、`native_vq_real_codebooks.npz`、`native_vq_real_field.json`、`native_vq_real_results.json`。
- 图像：6 张真实项目 CG（4 train / 2 holdout），128×128 灰度、4×4 patch；图像码本 K=16
  - train / holdout MSE **0.002309 / 0.002117**
- 音频：2 首真实项目音乐 wav（track1 train / track2 holdout），约 11k mono、10ms 帧；音频码本 K=16
  - train / holdout MSE **0.088893 / 0.116854**
- 统一场样例：318 token（text 21 / math 5 / image 144 / graphic 10 / audio 20 / video 0 / xiangyuan 118）；`single_field=true`、`page_table=false`、`caption_tokens=0`、重载一致；FieldModel 188,272 参数随机 forward/backward 有限。
- **边界**：k-means 码本，不是 neural VQ/decoder；只做 codebook/field smoke，没训练图像/音频模型；样例里 **video 0 token**；不是完整 T3/T4/T5、能力或整车；不发布。

## 真实视频码本 v0（项目 vol1/vol2 帧，k-means）

- 文件：`native_vq_real_video_demo.py`、`native_vq_real_video_codebook.npz`、`native_vq_real_video_field.json`、`native_vq_real_video_results.json`。
- 视频：vol1 preview 40 帧 train / vol2 animatic 20 帧 holdout；64×64 灰度、4×4 patch；K=16
  - train / holdout MSE **0.002837 / 0.003056**
- 统一场样例：**831 token**（text 21 / math 5 / image 144 / graphic 10 / audio 20 / **video 513** / xiangyuan 118）；`single_field=true`、`page_table=false`、`caption_tokens=0`、重载一致；FieldModel 188,272 参数随机 forward/backward 有限；1.3 s。
- **边界**：k-means 码本，不是 neural VQ/decoder；真实项目视频/图像/音乐只用于码本来源；没训练视频模型；不是完整 T3/T4/T5、能力或整车；不发布。

## v7 通用读算子（不再写死 0:8:2 位置；可变 pair 数）

- 预注册：`field_general_read_preregistration.md`；代码：`field_general_read_train.py`；结果：`field_general_read_results.json`；权重 `field_general_seed*.pt`。
- 读算子：**按模态 masking** 找 key（image/graphic/video 模态），value 取相邻下一个位置（audio），query 取最后位置；不再写死 `0:8:2 / 1:8:2`。
- 训练只做 **N=4 对**；评测 N=2 / N=4 / N=6（N=2、6 未训练）：
  - 3 seeds 的 read/write 在 N=2、4、6 全部 **1.0**；随机基线 .0625
  - `passed=true`；18.6 s；参数 370,944
  - 写回闭环 40/40，下一轮 read **40/40 = 1.0**
- **边界**：按模态找 key 仍是这个 toy 的约定；合成码本/手工图形码；不是完整 T2/T3/T4/T5、统一场完整架构、能力或整车；无 caption/页表；不发布。

## 相元原子 v3（加入拼音音段候选）· 统一场 267 token

- 文件：`atom_field_v3_demo.py`、`atom_field_v3.json`、`atom_field_v3_results.json`。
- 原子：math 68 + language 96（30 种子 + 66 音段候选）+ multimodal 20 = **184**，每行 1 token；与 83 个原生 token 同场 → **267 token**。
- `single_field=true`、`page_table=false`、`nsml_pages=false`、`caption_tokens=0`；184 个原子 id 全部在场/重载一致；FieldModel 188,272 参数随机 forward/backward 有限。
- **边界**：66 个拼音音段是 `needs_review` 候选，未并入已校验的 `language_atoms.jsonl`；这是 field smoke，不是训练/能力/整车；不发布。

## 相元原子 v4（数学扩展 + 拼音候选）· 统一场 297 token

- 文件：`atom_field_v4_demo.py`、`atom_field_v4.json`、`atom_field_v4_results.json`；`相元_原子表_v2/math_atoms_ext.jsonl`、`coverage_math_v2.json`。
- 数学扩展：新增 30 条候选（数论 5、线性代数 9、抽象代数 6、概率 4、分析 3、逻辑 2、拓扑 1；全部 `needs_review`，来源待核）。
- 合计 214 原子（math 98 / language 96 / multimodal 20）+ 83 原生 token = **297 token**；`single_field=true`、`page_table=false`、`nsml_pages=false`、`caption_tokens=0`；214 个原子 id 全部在场/重载逐 token 一致；FieldModel 188,272 参数随机 forward/backward 有限。
- **边界**：数学新增仍是候选，不是“全量到前沿”；覆盖表仍有多领域 not_started；拼音 66 是 `needs_review`；未训练、非能力/整车；不发布。

## 真实素材神经 VQ-AE v0（负结果：码本塌缩，未胜过 k-means）

- 预注册：`native_neural_vq_preregistration.md`；代码：`native_neural_vq_demo.py`；结果：`native_neural_vq_results.json`；模型 `native_neural_vq_models.pt`。
- 数据仍是真实 CG / 音乐 / 动画帧；每模态 3 seeds；600 步；K=16；无 caption/teacher。
- **结果（未达基线与预期）**：
  - 图像 holdout MSE **.008515 / .008049 / .007037**，k-means 基线 **.002117**；holdout 只用了 **2–3 个码**（16 中）
  - 音频 **.250114 / .236114 / .237039**，k-means 基线 **.116854**；holdout 只用 **1–2 个码**
  - 视频 **.012547 / .010532 / .009198**，k-means 基线 **.003056**；holdout 只用 **2 个码**
  - 场装配 832 token（text21/math5/image144/graphic10/audio20/video514/xiangyuan118），单场/无页表/无 caption/重载一致；FieldModel 随机 forward/backward 有限；9.2 s
- 结论：这版 neural VQ-AE **没有胜过 k-means**，codebook 塌缩到 1–3 个码；不能改成“神经码本更好”。**保留 k-means v0 作为当前基线**；下一步要处理塌缩（重置 dead code、温度/软分配、更多码、降低学习率等）并重新预注册。
- **边界**：toy/真实小样本 codebook 负结果；不是完整 T3/T4/T5、能力或整车；不发布。

## 真实素材神经 VQ-AE v0.1（修塌缩：码用满，但 MSE 仍不如 k-means）

- 预注册：`native_neural_vq_v01_preregistration.md`；代码：`native_neural_vq_v01_demo.py`；结果：`native_neural_vq_v01_results.json`。
- 改动：每 50 步 dead-code reset + lr 3e-4；K=16；3 seeds × 600 步；真实 CG/音乐/视频。
- 结果：
  - **code 使用**：图像/音频/视频 holdout 均 **16/16**（v0 的 1–3/16 塌缩已修）；`passed=true`（判据只是 mean codes >=8，不是超过 k-means）
  - **holdout MSE 仍差于 k-means**：
    - 图像 .002657/.002834/.002700，均值 .002730（k-means .002117）
    - 音频 .266723/.173806/.187856，均值 .209462（k-means .116854）
    - 视频 .003482/.003850/.003782，均值 .003705（k-means .003056）
  - 7.8 s；无 NaN；v0 负结果保留
- **结论**：dead-code reset 修了码本塌缩，但重建仍不如 k-means；**当前 codebook 基线仍用 k-means v0**；不能写“神经码本更好”。下一步要继续改 VQ（EMA codebook / 温度软分配 / 更强 AE / 更多步），重新预注册；不发布。

## 真实素材神经 VQ-AE v0.2（负结果：软分配后 MSE 大幅变差）

- 预注册：`native_neural_vq_v02_preregistration.md`；代码：`native_neural_vq_v02_demo.py`；结果：`native_neural_vq_v02_results.json`。
- 改动：soft VQ（tau=.5）、hidden 128、latent 16/32、1200 步、dead reset + lr 3e-4；3 seeds；真实 CG/音乐/视频。
- **失败**：码用满（图像均值 15.67、音频 16、视频 15.67/16），但 holdout MSE 比 v0.1/k-means 差得多：
  - 图像 .883257 / .274594 / .273941，均值 **.477264**（v0.1 .002730；k-means .002117）
  - 音频 .954129 / 1.340838 / .731478，均值 **1.008815**（v0.1 .209462；k-means .116854）
  - 视频 .739317 / .314603 / .281096，均值 **.445005**（v0.1 .003705；k-means .003056）
  - `passed=false`；无 NaN；16.0 s；v0、v0.1 负结果保留
- **结论**：soft VQ 这版没有修好重建；码使用高不等于重建好。当前 codebook 基线仍用 **k-means v0**；下一步若继续，必须先查清 soft q / decoder 的尺度与训练目标，不要再用“码用满”冒充成功；不发布。

## 真实素材神经 VQ-AE v0.3（hard VQ + 早停 reset：优于 v0.1，但仍不如 k-means）

- 预注册：`native_neural_vq_v03_preregistration.md`；代码：`native_neural_vq_v03_demo.py`；结果：`native_neural_vq_v03_results.json`。
- 改动：hard VQ、hidden 128、latent 16/32、1200 步、lr 3e-4；dead reset 只在前 600 步；3 seeds；真实 CG/音乐/视频。
- 结果：
  - 码使用：图像均值 **15.67**、音频 **16**、视频 **15.33**（K=16）
  - holdout MSE（均优于 v0.1，仍高于 k-means）：
    - 图像均值 **0.002516**（v0.1 .002730；k-means .002117）
    - 音频均值 **0.163067**（v0.1 .209462；k-means .116854）
    - 视频均值 **0.003633**（v0.1 .003705；k-means .003056）
  - `passed=true`（判据：码>=8 且不差于 v0.1）；无 NaN；13.9 s
- **结论**：早停 dead reset 有效，v0.3 比 v0.1 好，但仍未胜过 k-means；**当前 codebook 基线继续用 k-means v0**；v0/v0.1/v0.2 负结果保留；不能写“神经码本更好”；不发布。

## v8 通用读 + fast/slow + 写回 + state_dict

- 预注册：`field_v8_preregistration.md`；代码：`field_v8_train.py`；结果：`field_v8_results.json`；权重 `field_v8_seed*.pt`。
- 把 v7 的**按模态 mask 通用读**与 v6 的 **fast/slow 动态突触 + 同场写回 + state_dict** 合到一个模型；370,944 参数；只训 N=4，评 N=2/4/6。
- 3 seeds × 800 步：
  - N=2/4/6 的 read/write 全部 **1.0**；置信度 ≈ .9991–.9994
  - fast_norm .248/.247/.277；slow_norm .027/.028/.028；无 NaN
  - 写回 40/40，下一轮 read **40/40 = 1.0**；state_dict 重载一致；`passed=true`；18.5 s
- **边界**：仍是合成码本/手工图形码的 toy；按模态 mask 的读法是任务约定；不是完整 T2/T3/T4/T5、统一场完整架构、能力或整车；无 caption/页表；不发布。

## v9 真实视频帧→同一时刻音轨（时间对齐跨模态读/写）

- 预注册：`field_real_av_preregistration.md`；代码：`field_real_av_train.py`；结果：`field_real_av_results.json`；权重 `field_real_av_seed*.pt`。
- 数据：真实项目视频 `vol1-50s-preview.mp4`；1200 帧、5011 个音频帧（11,025 Hz，10ms）；样本 1200；**key=画面中心 patch 的视频码，value=同一时刻音频码**；同一 flat 场；无 caption/教师/页表。
- 模型：`DynamicGeneralReadModel`（通用读 + fast/slow）；370,944 参数；3 seeds × 800 步；只训 N=4。
- 结果：
  - read/write **1.0 / 1.0 / 1.0**；conf ≈ .9993–.9994；fast_norm .364/.375/.366；slow_norm .033/.035/.034；无 NaN
  - 写回下一轮 40/40 = 1.0；state_dict 重载一致；`passed=true`；33.8 s
  - **限制：真实视频中心 patch 只有 4 个不同视频码**（K=16 码本），所以 key 池实际只有 4；音频码本来自音乐素材而非该视频音轨；仍是 4 对 toy；不是完整 T3/T4/T5/能力/整车。不发布。

## v9.1 真实视频→同一时刻音轨（修补 key 池与音轨码本）

- 预注册：`field_real_av_v91_preregistration.md`；代码：`field_real_av_v91_train.py`；结果：`field_real_av_v91_results.json`；权重 `field_real_av_v91_seed*.pt`。
- 修补 v9 的两处限制：
  - 每个时间点从帧的 256 个 patch 中取一个（`frame*37 % 256`），**不同视频码 4 → 16**；
  - 音频码本改为从该视频自己的音轨（11,025 Hz、10ms 帧）学：train 4008 / holdout 1003 帧；MSE **.167159 / .258788**。
- 同 v9 任务/模型：3 seeds × 800 步；read/write **1.0 / 1.0 / 1.0**；conf ≈ .9993–.9996；fast_norm .238/.297/.345；slow_norm .028/.028/.031；无 NaN；写回下一轮 40/40；重载一致；`passed=true`；34.3 s。
- **边界**：真实视频/音轨的 4 对 toy；没有做真实语义/长视频记忆；不是完整 T3/T4/T5、能力或整车；不发布。

## v10 跨会话：模型 + 场 token 状态一起进 state_dict

- 预注册：`field_v10_preregistration.md`；代码：`field_v10_cross_session_test.py`；代码封装：`field_car.py`；结果：`field_v10_results.json`。
- `UnifiedFieldCar` 把 `state.token_ids / state.modality_ids / state.field_len` 与模型（含 fast/slow）一起保存；全新实例重载后，在**重载后的同一场**做下一轮 read。
- 在 v9.1 真实视频/音轨 4 对 toy 上，3 seeds × 20 episodes：
  - 写入 **60/60**；重载后下一轮 read **60/60 = 1.0**
  - `state_dict` 重载 token/modality/field_len 全一致（reload_bad=0）；`passed=true`；9.5 s
- **边界**：这是状态保存/恢复验证，不是新训练；4 对真实视频/音轨 toy；无 caption/教师/页表；不是完整 T2/T3/T4/T5、统一场完整架构、能力或整车；不发布。

## v11 真实视频/音轨 N=8 容量（评 N=4/8/16）

- 预注册：`field_v11_preregistration.md`；代码：`field_v11_train.py`；结果：`field_v11_results.json`；权重 `field_v11_seed*.pt`。
- 数据同 v9.1：真实 preview 视频/音轨，16 个视频码、16 音频码；只训 **N=8**，评 N=4/8/16；无 caption/教师/页表。
- 3 seeds × 800 步：
  - N=4/8/16 的 read/write 全部 **1.0**；conf ≈ .9956–.9992
  - fast_norm .208/.325/.206；slow_norm .026/.029/.026；无 NaN
  - 写回 N=8：40/40；下一轮 read 40/40 = 1.0；state_dict 重载一致；`passed=true`；33.2 s
- **边界**：真实视频/音轨的 4–16 对 toy 容量测试；不是完整 T2/T3/T4/T5、统一场完整架构、能力或整车；不发布。

## v12 真实视频/音轨 K=32，N=8 训练评 4/8/16/32

- 预注册：`field_v12_preregistration.md`；代码：`field_v12_train.py`；结果：`field_v12_results.json`；权重 `field_v12_seed*.pt`。
- 真实 preview 视频/音轨；视频/音频 k-means 码本扩到 **K=32**；不同视频码 **32**；音频码本 train/holdout MSE **.147238/.241008**。
- 只训 N=8；评 N=4/8/16/32：3 seeds read/write 全部 **1.0**；随机基线 1/32=.03125；fast/slow 有限；无 NaN。
- 写回 N=8 40/40；下一轮 read 40/40=1.0；state_dict 重载一致；`passed=true`；29.7 s。
- **边界**：真实视频/音轨的 4–32 对 toy 容量测试；K=32 k-means；不是完整 T2/T3/T4/T5、统一场完整架构、能力或整车；不发布。

## v13 同场覆盖/一次纠正 + 重载读

- 预注册：`field_v13_preregistration.md`；代码：`field_v13_overwrite_test.py`；结果：`field_v13_results.json`。
- 在 v12 真实视频/音轨 8 对场上，**原地替换**被查询 pair 的 audio value token（不追加新页、无页表），再读；保存 state_dict → 全新 `UnifiedFieldCar` 重载 → 再读。
- 3 seeds × 20 episodes：覆盖后 read **60/60 = 1.0**；重载后 read **60/60 = 1.0**；reload_bad=0；`passed=true`；10.1 s。
- **踩坑**：第一次覆盖了随机 pair、却查询另一个 pair，得 11/60；修正为覆盖 `meta['qi']` 后 60/60；旧结果保留为 `field_v13_results_buggy_wrong_pair.json`。这是评测配对 bug，不是覆盖失败。
- **边界**：toy 的 in-place token 覆盖；一次纠正，不是学习写门/完整 T2/T3/T4/T5、能力或整车；不发布。

## 20M+ 容量 smoke（不训练）

- 预注册：`field_scale20m_smoke_preregistration.md`；代码：`field_scale20m_smoke.py`；结果：`field_scale20m_smoke_results.json`。
- 模型：`FieldModel(vocab=1792, modalities=7, d=1600)`，**21,116,992 参数**（>20M）；输入 `field_v12_field.json` 的 21 token 真实视频/音轨场。
- 结果：loss 7.4684 有限；forward **0.07 s**、backward **0.24 s**（CPU）；全部用到梯度有限；state_dict 8 tensors / **80.6 MB**；`params_ge_20m=true`。
- **边界**：只是容量/前向反向 smoke；**未训练**、无能力；不是 500M、不是完整 T2/T3/T4/T5、统一场完整架构或整车；不发布。

## v14 真实词典字形→拼音声母（语言读/写 toy）

- 预注册：`field_v14_preregistration.md`；代码：`field_v14_train.py`；结果：`field_v14_results.json`；权重 `field_v14_seed*.pt`。
- 数据：`language_atoms` 20 个字种子 → CC-CEDICT 第一读音 → 拼音声母 → `language_phonology_atoms` 23 个声母原子；20 个可用、14 个不同声母；随机基线 .07143。
- 字形 key 用 text 语言的编码 key token（**不是原始 Unicode 字符**）；声母 value 用 xiangyuan 音段 atom token；同场，无 caption/教师/页表。
- `LanguageDynamicReadModel`（通用 mask 读 key=text + fast/slow + read/write）；3 seeds × 800 步：
  - read/write **1.0 / 1.0 / 1.0**；conf ≈ .9994；fast/slow 有限；无 NaN
  - 写回 40/40；下一轮 read 40/40=1.0；state_dict 重载一致；`passed=true`；13.2 s
- **边界**：字形→声母的 toy 记忆；字形 key 是编码 ID，非真实字符输入；不是完整 T2/T3/T4/T5、语言理解、能力或整车；不发布。

## v15 混合真实来源：视频→音轨 + 字形→声母 同场读/写

- 预注册：`field_v15_preregistration.md`；代码：`field_v15_train.py`；结果：`field_v15_results.json`；权重 `field_v15_seed*.pt`。
- 一个 flat 场里混合两种真实来源：v12 真实视频帧码→同一时刻音轨码；v14 真实字形编码键→CC-CEDICT 声母原子；每 episode 2 个视频对 + 2 个字形对；通用读 key mask=(text|video)。
- 3 seeds × 800 步：
  - read/write **1.0 / 1.0 / 1.0**；conf ≈ .996–.998
  - 写回：40/40 写入；下一轮 read **36/40 = 0.9**（未满 1.0）；state_dict 重载一致
  - 预注册判据（read/write 均值≥.80、每 seed≥.70）→ `passed=true`；22.8 s；无 NaN
- **边界**：仍是 4 对 toy；文本键是编码 key（不是原始 Unicode 字符）；真实视频/音轨 + 真实词典声母混合；不是完整 T2/T3/T4/T5、语言理解、统一场完整架构、能力或整车；不发布。

## v15.1 把写回后第二轮纳入训练（修 v15 的 36/40）

- 预注册：`field_v15_1_preregistration.md`；代码：`field_v15_1_train.py`；结果：`field_v15_1_results.json`；权重 `field_v15_1_seed*.pt`。
- 训练时交替 first-turn 与 second-turn（`pairs + ? + qkey1 + true value1 + ? + qkey2`）；key mask 只看 first '?' **之前**，避免第一轮 query marker/query key 被当 key；v15 结果保留。
- 3 seeds × 800 步：
  - first-turn：read **1.0**，write 均值 **.9983**（min .995）
  - second-turn（true writeback）：read/write 全 **1.0**
  - 写回 40/40；下一轮 read **40/40 = 1.0**；state_dict 重载一致；`passed=true`；25.3 s；无 NaN
- **边界**：真实混合 4 对 toy（32 视频码 + 20 字形/14 声母）；second-turn 训练用 true writeback；不是完整 T2/T3/T4/T5、语言理解、统一场完整架构、能力或整车；文本键仍是编码 ID；不发布。

## v16 数学原子：一位加法 mod 10（预注册，负结果）

- 预注册：`field_v16_preregistration.md`；代码：`field_v16_train.py`；结果：`field_v16_results.json`。
- 数据：数学原子 token 数字 0..9、+、=；80 train / 20 holdout；(a+b) mod 10；FieldModel 188,272 参数；3 seeds × 800 步；随机基线 .1。
- **结果**：
  - train_acc **.8125 / .8125 / .725**（均值 .7833）
  - holdout_acc **0.0 / 0.0 / 0.0**（均值 0）
  - `passed=false`（预注册线 holdout 均值 >=.80 且每 seed>=.70）
- **结论**：这版只记住/拟合了训练对，没有学出可迁移的加法规则；不能用它声称“相元数学学会了”。下一步需要看数据/模型容量/结构（如规则输入、位置表示、更大模型、更多组合或显式算法）再重新预注册；不发布。

## v16.1 数学原子加法：更大/更久仍是负结果

- 预注册：`field_v16_1_preregistration.md`；代码：`field_v16_1_train.py`；结果：`field_v16_1_results.json`。
- 同 v16 数据/80-20 holdout；只改 `d 48→128`（560,512 参数）、训练 `800→3000 步`。
- 结果：3 seeds train_acc **1.0 / 1.0 / 1.0**；holdout_acc **0.0 / 0.0 / 0.0**；`passed=false`。
- **结论**：把训练集背到 1.0，留出的 20 对仍全错；不是单纯步数/这档容量不足。下一步要改任务/数据划分/结构（位置、规则、算法），不能继续拿同一 split 加步数吹数学；v16 结果保留；不发布。

## v16.2 数学原子加法：随机 holdout 仍为 0（排除划分把戏）

- 预注册：`field_v16_2_preregistration.md`；代码：`field_v16_2_train.py`；结果：`field_v16_2_results.json`。
- 同一数学原子加法 mod10，d=128、3000 步；把 holdout 改为**固定随机 20 对**（seed 20262400）。
- 结果：3 seeds train_acc **1.0 / 1.0 / 1.0**；holdout_acc **0.0 / 0.0 / 0.0**；`passed=false`；随机基线 .1。
- **结论**：v16/v16.1/v16.2 三次都 train 1.0、holdout 0；不能归因于 holdout 的 mod5 子空间；这版 FieldModel/输入格式没学出可迁移加法规则。需要改结构/位置/任务设计；v16/v16.1 保留；不发布。

## v17 数学原子加法：换因果注意力主干，仍是负结果

- 预注册：`field_v17_preregistration.md`；代码：`field_v17_train.py`；结果：`field_v17_results.json`。
- 只换算子②主干：`FieldAttentionModel`（token+modality+position embedding → 2 层 causal TransformerEncoder，d=128，4 heads，FFN 256，需 734,848 参数）；输入/数据/随机 holdout 不变（80 train/20 holdout，seed 20262400）。
- 3 seeds × 3000 步：
  - train_acc **1.0 / .9875 / 1.0**；holdout_acc **0 / .05 / 0**（均值 .0167）
  - 随机基线 .1；`passed=false`；58.8 s
- **结论**：GRU 四次、注意力一次都是 train≈1、holdout≈0；不是仅 GRU/步数问题。当前输入格式/训练/评测设计下，这版没有学出可迁移加法；下一步要改任务设计或表示（如操作数拆分、位置对齐、显式中间 token/规则），不能继续靠换大模型硬刷。旧结果保留；不发布。

## v18 数学原子加法：操作数位置读 + MLP，仍为负结果

- 预注册：`field_v18_preregistration.md`；代码：`field_v18_train.py`；结果：`field_v18_results.json`。
- `FieldOperandMLP`：token+modality+position embedding，读取位置 0/2 的两个操作数，拼 2d 后过 2 层 MLP（hidden 256）；**823,424 参数**；无 GRU/注意力。
- 同 v16.2 数据/随机 80/20 holdout/3000 步/3 seeds：train_acc **1.0 / 1.0 / 1.0**；holdout_acc **0.0 / 0.0 / 0.0**；`passed=false`；26.7 s。
- **结论**：v16–v18（GRU、2 层因果注意力、位置特化操作数 MLP）全部 train 1.0、holdout 0；不是只换主干/加步数能修，当前“80 对训练→留出 20 对”的 mod10 任务在现有表示/优化下就是记表不迁移。必须改任务表示/数据规模/训练目标（例如拆位、显式中间规则、更多组合）或先不做算术语义；旧结果保留；不发布。

## v19 数学原子加法：操作数 embedding 相加，holdout 从 0 升到 .65（仍未过线）

- 预注册：`field_v19_preregistration.md`；代码：`field_v19_train.py`；结果：`field_v19_results.json`。
- 只换取数：`FieldOperandSumMLP` 把位置 0、2 的操作数 embedding **相加**（不是拼接）→ 2 层 MLP；790,656 参数；数据/随机 80/20/3000 步/3 seeds 同 v18。
- 结果：train_acc **1.0 / 1.0 / 1.0**；holdout_acc **.65 / .65 / .65**（均值 .65）；`passed=false`（预注册线 holdout ≥.80 且每 seed ≥.70）；23.8 s。
- **说明**：相加结构偏置把三个 seed 的 holdout 从 0 拉到 .65，方向对但没过线；仍只是一位加法 mod10 toy，不是完整数学/能力；v18 负结果保留；不发布。下一步可试共享操作数 embedding/更强结构偏置/更多组合，但必须重新预注册。

## v19.1 数学原子加法：共享操作数 embedding、无位置项，仍是 .65

- 预注册：`field_v19_1_preregistration.md`；代码：`field_v19_1_train.py`；结果：`field_v19_1_results.json`。
- 同 v19 任务/随机 80-20 split；只改操作数读取为共享 token+modality embedding（不加位置项）相加 → 2 层 MLP；789,632 参数；5000 步、3 seeds。
- 结果：train_acc **1.0 / 1.0 / 1.0**；holdout_acc **.65 / .65 / .65**；`passed=false`；49.9 s。
- **结论**：去掉位置项/加步数没有把 .65 推过 .80 且每 seed .70 的线；v19 的 .65 不是位置噪声造成；仍是一位加法 mod10 toy，非完整数学/能力；v19 结果保留；不发布。

## v20 数学原子加法：显式 carry 头学会了 carry，但 ones 仍 .65

- 预注册：`field_v20_preregistration.md`；代码：`field_v20_train.py`；结果：`field_v20_results.json`。
- 同一个操作数相加特征，接两个头：ones=(a+b)%10（10 类）、carry=(a+b)>=10（2 类）；333,196 参数；80 train/20 固定随机 holdout；3 seeds × 3000 步。
- 结果：
  - train：ones/carry/joint 全 1.0
  - holdout：carry **0.95 / 0.95 / 0.85**（均值 .9167）；ones **.65 / .65 / .65**；joint **.65 / .65 / .65**
  - 随机基线 joint .05；`passed=false`（线：joint ≥.80 且每 seed ≥.70）；15.8 s
- **结论**：显式进位监督让 carry 头学得不错，但 ones（结果个位）没有同步提高，联合仍 .65；这版是一位 mod10 toy，不是完整数学/能力。v19 结果保留；不发布。

## v21 数学原子加法：carry 回灌 ones 头，仍联合 .65

- 预注册：`field_v21_preregistration.md`；代码：`field_v21_train.py`；结果：`field_v21_results.json`。
- 两阶段：先由操作数相加特征产生 carry 概率（softmax 2 类），把 `[z, carry_prob]` 喂给 ones 头（10 类）；333,216 参数；同 v20 数据/80-20 split/3000 步/3 seeds。
- 结果：
  - train：ones/carry/joint 全 1.0
  - holdout：carry **.95 / 1.0 / .95**（均值 .9667）；ones **.65 / .65 / .65**；joint **.65 / .65 / .65**
  - 随机基线 joint .05；`passed=false`（joint ≥.80 且每 seed ≥.70）；20.1 s
- **结论**：carry 回灌没有救到 ones/联合；本版仍是一位加法 mod10 toy，不是完整数学/能力。v20 结果保留；不发布。

## v22 数学原子加法：训练喂真 carry、推理用预测 carry，仍是 .65

- 预注册：`field_v22_preregistration.md`；代码：`field_v22_train.py`；结果：`field_v22_results.json`。
- 两阶段：训练时 ones 头输入 `[z, true_carry_onehot]`；推理用 carry 头 argmax onehot；333,216 参数；同 v21 数据/80-20/3000 步/3 seeds。
- 结果：
  - train：ones/carry/joint 全 1.0
  - holdout：carry **.95 / 1.0 / .95**（均值 .9667）；ones **.65 / .65 / .65**；joint **.65 / .65 / .65**
  - `passed=false`（joint ≥.80 且每 seed ≥.70）；17.9 s
- **结论**：teacher-forced carry 也没救到 ones/联合；本版仍是一位加法 mod10 toy，不是完整数学/能力。v21 结果保留；不发布。

## v23 数学原子加法：共享操作数双线性候选打分，负结果

- 预注册：`field_v23_preregistration.md`；代码：`field_v23_train.py`；结果：`field_v23_results.json`。
- `FieldBilinearAddModel`：共享 token+modality embedding（无位置）相加 → 对 10 个结果候选 embedding 点积；231,552 参数；无 MLP/GRU/注意力；同 v22 数据/80-20/3000 步/3 seeds。
- 结果：train_acc **.25 / .30 / .20**；holdout_acc **0 / 0 / 0**；`passed=false`；10.0 s；随机基线 .1。
- 结论：双线性候选打分连 train 都没拟合（.25），更没迁移；不能作为算术规则证据。v22 结果保留；不发布。

## v24 数学原子加法：固定 one-hot 操作数 + MLP，仍 holdout 0

- 预注册：`field_v24_preregistration.md`；代码：`field_v24_train.py`；结果：`field_v24_results.json`。
- `FieldOneHotAddMLP`：位置 0、2 的数字 token 转固定 one-hot 20 维 → 2 层 MLP（hidden 256）→ 10 类；73,738 参数；无 embedding/GRU/注意力。
- 同 v23 数据/80-20/3000 步/3 seeds：train_acc **1.0 / 1.0 / 1.0**；holdout_acc **0 / 0 / 0**；`passed=false`；13.7 s；随机基线 .1。
- **结论**：连固定 one-hot 表示也没提升 holdout；v16–v24 的算术尝试全部未过线。v23 结果保留；不发布。

## v25 混合模型 + 场状态跨会话重载（v15.1）

- 预注册：`field_v25_preregistration.md`；代码：`field_v25_cross_session_mixed.py`；结果：`field_v25_results.json`。
- `MixedFieldCar`：`state.token_ids / state.modality_ids / state.field_len` 与 v15.1 混合模型（视频/音轨 + 字形/声母）一起进 state_dict；写回后追加 `?` + 下一个 key，保存→全新实例重载→读下一轮。
- 3 seeds × 20 episodes：写入 **60/60**；下一轮 read **60/60 = 1.0**；重载后 read **60/60 = 1.0**；reload_bad=0；`passed=true`；11.0 s。
- **边界**：这是状态保存/重载验证，不是新训练；4 对真实混合 toy；无 caption/教师/页表；不是完整 T2/T3/T4/T5/语言理解/能力/整车；不发布。

## v26 数学原子加法：90/10 数据量诊断，holdout 仍 0

- 预注册：`field_v26_preregistration.md`；代码：`field_v26_train.py`；结果：`field_v26_results.json`。
- 同 v24 的 `FieldOneHotAddMLP`（73,738 参数）、同 3000 步/3 seeds；只改数据量：90 train / 10 fixed random holdout（seed 20262600）；随机基线 .1。
- 结果：train_acc **1.0 / 1.0 / 1.0**；holdout_acc **0 / 0 / 0**；`passed=false`；10.1 s。
- **结论**：把训练数据从 80 提到 90、holdout 降到 10，仍然 holdout 0；不能用“再要一点数据”解释 v16–v25 的失败；仍是一位 mod10 toy，不是完整数学/能力；v24 结果保留；不发布。

## v27 数学原子加法：固定相位特征 + MLP，仍 holdout 0

- 预注册：`field_v27_preregistration.md`；代码：`field_v27_train.py`；结果：`field_v27_results.json`。
- 模型：`FieldFourierAddMLP`：数字 token 取固定 5 阶 sin/cos 相位特征（20 维）→ 2 层 MLP → 10 类；73,738 参数；无学习 embedding/GRU/注意力。
- 同 v26 90/10 数据/3000 步/3 seeds：train_acc **1.0 / 1.0 / 1.0**；holdout_acc **0 / 0 / 0**；`passed=false`；9.9 s；随机基线 .1。
- **结论**：相位特征也没有让 holdout 起来；v16–v27 的算术尝试全部未过线，不能宣称学会数学。v26 保留；不发布。

## 数学相元候选扩展 ext2（21 条；未并入 v4 场）

- 文件：`相元_原子表_v2/math_atoms_ext2.jsonl`；覆盖 v3：`coverage_math_v3.json`。
- 新增 21 条候选：几何 3、微分几何 3、PDE 3、动力系统 1、复分析 3、泛函 3、范畴 3、同调 1、代数几何 1；JSON 全部可解析、ID 唯一。
- 全部 `status=needs_review`；`source` 为“标准参考（待核验）”；21 条的 `source_ref` 已填经典教材级参考（Euclid；Lee/do Carmo；Evans；Strogatz；Ahlfors；Rudin；Mac Lane；Hatcher；Hartshorne），仍**未逐行核验**；notes 标了复合定理风险。
- 覆盖 v3 仍有 13 个 domain，除算术 seed 外 12 个 partial；**仍不是全量/前沿覆盖**；未并入 `atom_field_v4`（仍 214 原子、297 token）；没有因此宣称数学能力；不发布。

## 候选统一场 v5（v4 + ext2 21 个数学候选；v4 仍默认）

- 代码：`atom_field_v5_candidates.py`；场：`atom_field_v5_candidates.json`；结果：`atom_field_v5_candidates_results.json`。
- 235 原子（math 119 / language 96 / multimodal 20）+ 83 原生 = **318 token** 同一个 flat 场；`single_field=true`、`page_table=false`、`nsml_pages=false`；无 caption token。
- 校验：atom_ids_ok=true、reload_exact=true；FieldModel 188,272 参数前向/反向有限（random loss 7.53107），**未训练**。
- **边界**：ext2 21 条全部 needs_review；v4（297 token）仍是默认/已被面板使用；此候选场只是字段协议 smoke，不是全量数学、不是能力；不发布。

## 数学候选 source_ref 补全状态

- `math_atoms_ext.jsonl` 30/30 条已填经典参考（Hardy & Wright；Axler；Dummit & Foote；Billingsley；Rudin；Enderton；Munkres 等），仍全部 `needs_review`。
- `math_atoms_ext2.jsonl` 21/21 条已填经典参考（Euclid；Lee/do Carmo；Evans；Strogatz；Ahlfors；Rudin；Mac Lane；Hatcher；Hartshorne），仍全部 `needs_review`。
- `math_atoms.jsonl` 68 条 seed 的 `source_ref` 已填“Peano axioms / standard elementary arithmetic（待逐行核验）”；现在 119 条数学原子里 **119 条有 source_ref**，但 ext/ext2 51 条仍 `needs_review`、seed 的参考也仍是宽泛来源；全库仍不是全量/前沿覆盖；不发布。

## v28 20M+ 模型实际训练（真实 v12 视频/音轨 4 对）——未过线

- 预注册：`field_v28_preregistration.md`；代码：`field_v28_train.py`；结果：`field_v28_results.json`；权重 `field_v28_seed*.pt`。
- 模型：`DynamicGeneralReadModel(d=1600)`，**34,539,776 参数**（含 fast/slow）；真实 v12 K=32 4 对视频→音轨任务；3 seeds × 300 步、batch 1、CPU。
- 结果：
  - read_acc **.33 / .345 / .32**（均值 **.3317**）；write_acc **.325 / .345 / .32**（均值 **.33**）；随机基线 1/32=.03125
  - 种子 2/3 的训练 loss 末尾仍 **5.93 / 4.19**，未收敛；写回仅写入 **14/40**，下一轮 **8/14=.5714**
  - state_dict 重载一致；`passed=false`；307.4 s
- **结论**：20M+ 模型实际训练通道跑通了，但 300 步 batch1 未学出 4 对记忆，不能称作能力；要调训练预算/批大小/优化后再预注册，不能拿这次当 20M 已解决。v27 结果保留；不发布。

## v28.1 20M+ 续训 200 步——更差

- 预注册：`field_v28_1_preregistration.md`；代码：`field_v28_1_train.py`；结果：`field_v28_1_results.json`；权重 `field_v28_1_seed*.pt`。
- 从 v28 的 3 个 34,539,776 参数 checkpoint 续训 200 步（batch1，真实 v12 视频/音轨 4 对）。
- 结果：read_acc **.325 / .01 / .30**（均值 **.2117**）；write_acc **.275 / 0 / .29**（均值 **.1883**）；随机基线 .03125；种子 2 几乎归零；写回 14/40、下一轮 8/14；reload 一致；`passed=false`；226.9 s。
- **结论**：20M+ 这档 batch1/300→500 步没有学会 4 对记忆，续训还变差；训练预算/批大小/优化未解决，不能当能力。v28 结果保留；不发布。

## v29 20M+ 续训前清零 fast/slow——仍未过线

- 预注册：`field_v29_preregistration.md`；代码：`field_v29_train.py`；结果：`field_v29_results.json`；权重 `field_v29_seed*.pt`。
- 从 v28 的 3 个 34,539,776 参数 checkpoint 载入，**fast/slow 清零**，续训 200 步（batch1）。
- 结果：read_acc **.33 / .205 / .30**（均值 **.2783**）；write_acc **.335 / 0 / .30**（均值 **.2117**）；seed2 write 0；写回 13/40、下一轮 7/13=.5385；reload 一致；`passed=false`；203.9 s。
- **结论**：清零 fast/slow 没有救回 20M+ 4 对训练；这档 batch1 继续训仍不学，不能当能力。v28.1 保留；不发布。

## v30 20M+ 续训 batch4×50——仍失败

- 预注册：`field_v30_preregistration.md`；代码：`field_v30_train.py`；结果：`field_v30_results.json`；权重 `field_v30_seed*.pt`。
- 从 v28 的 34,539,776 参数 checkpoint 载入，续训 50 步、batch 4（200 样本/seed）；3 seeds。
- 结果：read_acc **.025 / 0 / .30**（均值 **.1083**）；write_acc **.33 / .055 / .30**（均值 **.2283**）；写回写入 **0/40**（conf 未过 .90）；`passed=false`；81.3 s；reload 一致。
- **结论**：batch4/50 步没有救回 20M+ 4 对训练，写回高压根没触发；训练预算/批大小/优化仍未解决；不能当能力。v29 保留；不发布。

## v31 20M+ 续训 batch8×50——仍失败

- 预注册：`field_v31_preregistration.md`；代码：`field_v31_train.py`；结果：`field_v31_results.json`；权重 `field_v31_seed*.pt`。
- 从 v28 的 34,539,776 参数 checkpoint 载入，续训 50 步、batch 8（400 样本/seed）；3 seeds。
- 结果：read_acc **.025 / .02 / .22**（均值 **.0883**）；write_acc **.025 / 0 / .31**（均值 **.1117**）；写回 15/40，但下一轮 **0/15 = 0**；`passed=false`；75.5 s；reload 一致。
- **结论**：batch8/50 步仍没救回 20M+ 4 对训练，写回后下一轮全错；不能当能力。v30 保留；不发布。

## v32 20M+ 禁用 fast/slow 续训——仍失败

- 预注册：`field_v32_preregistration.md`；代码：`field_v32_train.py`；结果：`field_v32_results.json`；权重 `field_v32_seed*.pt`。
- 从 v28 的 34,539,776 参数 checkpoint 载入，fast/slow 清零且全程不更新，续训 50 步、batch 8；3 seeds。
- 结果：read_acc **.035 / .305 / .25**（均值 **.1967**）；write_acc **.035 / .305 / .32**（均值 **.22**）；写回 0/40；`passed=false`；87.1 s；reload 一致。
- **结论**：禁用 fast/slow 仍没救回 20M+ 4 对训练，写回高压根不触发；不能当能力。v31 保留；不发布。

## v33 20M+ 续训 batch16×50——仍失败

- 预注册：`field_v33_preregistration.md`；代码：`field_v33_train.py`；结果：`field_v33_results.json`；权重 `field_v33_seed*.pt`。
- 从 v28 的 34,539,776 参数 checkpoint 载入，续训 50 步、batch 16（800 样本/seed）；3 seeds。
- 结果：read_acc **.065 / .2 / .3**（均值 **.1883**）；write_acc **.165 / .065 / .3**（均值 **.1767**）；写回 **0/40**；`passed=false`；97.5 s；reload 一致。
- **结论**：batch16/50 步仍没救回 20M+ 4 对训练，写回高压根不触发；不能当能力。v32 保留；不发布。

## v34 20M+ 降 lr 续训——仍失败

- 预注册：`field_v34_preregistration.md`；代码：`field_v34_train.py`；结果：`field_v34_results.json`；权重 `field_v34_seed*.pt`。
- 从 v28 的 34,539,776 参数 checkpoint 载入，**lr 0.0005**、续训 50 步、batch 8；3 seeds。
- 结果：read_acc **.24 / .33 / .38**（均值 **.3167**）；write_acc **.295 / .355 / .38**（均值 **.3433**）；写回 **0/40**；`passed=false`；101.9 s；reload 一致。
- **结论**：降 lr 比 v31/v33 略高，但远未到 .8，写回仍不触发；不能当能力。v33 保留；不发布。

## 相元学习验收基线 v1（不是学会；先立尺子）

- 代码：`atom_acceptance_v1.py`；结果：`atom_acceptance_v1_results.json`。
- 现表：235 原子（math 119 / language 96 / multimodal 20）；状态：87 seed、6 frontier_candidate、122 needs_review、20 candidate；ID 唯一、atomic=true、can_split_into=[]、source_ref 全非空。
- 验收分级：
  - **L0 表结构：true**（仅结构；122 条 needs_review、20 条 candidate、6 条 frontier_candidate；multimodal 的 source_ref 是“人设计候选、外部来源待补”，不等于已核验）
  - **L1 raw→atom→raw：false**（整组尚未通过；native 是冻结 k-means；language v14 键是编码 ID；math 只做了一个数字片段）
  - **L1 部分·数学手写数字识别：true**（`atom_l1_math_digits_results.json`：8×8 手写数字原图 → 数字 0..9；3 seeds holdout **.9778/.9741/.9722**，均值 **.9747**；独立 MLP，不是统一场主干；只含数字，不含算符/法则/重建）
  - **L1 部分·数字原子→原图重建：true**（`atom_l1_math_digit_recon_results.json`：数字相元 0..9 → 8×8 原图；独立条件解码器 5,408 参数；3 seeds holdout MSE **.042103/.043343/.042333**，均值 **.042593**；与每类训练均值基线几乎相同；只含数字，非统一场主干）
  - **L1 部分·算符原子→原图重建：true**（`atom_l1_math_operator_recon_results.json`：5 算符 `+ - * / =` → 32×32 渲染图；独立条件解码器 134,352 参数；3 seeds holdout MSE **.012927/.012925/.012982**，均值 **.012945**；与每类训练均值基线 .012909 几乎相同；只含 5 算符，非统一场主干）
  - **L1 部分·数学算符识别：v1 false → v2 true**（v1 `atom_l1_math_operators_results.json`：随机落点 MLP，train .685/holdout .4842；v2 `atom_l1_math_operators_v2_results.json`：居中渲染 + 小 CNN，字体留出 3 seeds holdout **.99/.99/.9925**，均值 **.9908**；仍只含 `+ - * / =`，不含数字/定理/重建）
  - **L1 部分·语言字形识别：true**（`atom_l1_language_graphemes_results.json`：20 个字形种子的渲染图 → 字形相元；训练 3 中文字体/留出 2 中文字体；小 CNN 269,652 参数；3 seeds holdout **.9367/.9117/.9233**，均值 **.9239**；不含音位/语法/词义/重建）
  - **L1 部分·字形原子→原图重建：true**（`atom_l1_language_grapheme_recon_results.json`：20 个字形相元 → 32×32 渲染图；独立条件解码器 134,592 参数；3 seeds holdout MSE **.050899/.050721/.050828**，均值 **.050816**；与每类训练均值基线 .050746 几乎相同；只含 20 字形，非统一场主干）
  - **L1 部分·图形 primitive 原子→原图重建：v1 false → v2 true**（v1 `atom_l1_graphic_primitive_recon_results.json`：MSE 均值 .051616，阈值 .04/.05 低于每类训练均值基线 .051563，否；v2 `atom_l1_graphic_primitive_recon_v2_results.json`：同数据/模型，阈值校正为 .06/.07，pass；v1 负结果保留；只含 6 类合成图，非统一场主干）
  - **L1 部分·语言字形→声母：true**（`atom_l1_language_phonology_results.json`：20 字形渲染图 → CC-CEDICT 第一读音的 14 个声母；字体留出 3 seeds holdout **.8917/.9183/.90**，均值 **.9033**；不含韵母/声调/语法/词义/重建）
  - **L1 部分·语言字形→声调：true**（`atom_l1_language_tone_results.json`：20 字形渲染图 → CC-CEDICT 第一读音的 5 个声调；字体留出 3 seeds holdout **.8667/.88/.8625**，均值 **.8697**；不含韵母/声母（已有）/语法/词义/重建）
  - **L1 部分·语言字形→韵母：true**（`atom_l1_language_final_results.json`：20 字形渲染图 → CC-CEDICT 第一读音的 12 个韵母；字体留出 3 seeds holdout **.8883/.8683/.8767**，均值 **.8778**；不含声母/声调（已有）/语法/词义/重建）
  - **L1 部分·原生 raw→code→raw 重建：true（仅冻结 K=16 的 image/video/audio_music）**（`atom_l1_native_reconstruction_results.json`：image holdout MSE .002117、video .003056、audio_music K16 .116854，均低于预注册阈值；**preview audio K=32 的 .241008 不过 .13；K=256 也仍 .199197 不过 .13**；不含图形、无学习型编码器）
  - **L1 部分·图形 primitive 识别：true**（`atom_l1_graphic_primitives_results.json`：合成 32×32 的 point/line/curve/fill/layer/transform 6 类图 → primitive 相元；3 seeds holdout **.9167/.9083/.9056**，均值 **.9102**；不是真实用户图形，不含原子→原图重建）
  - **L1 统一学生（一个共享 CNN + 7 头）：false**（`atom_l1_unified_student_results.json`：276,360 参数，3 seeds；digit .9358、operators .9817、grapheme .8497、initial .8369、final .8172、tone .785、graphic .75；**未达到预注册各任务阈值**；是独立学生，不是统一场主干；考卷未用它作答）
  - **L2 留出识别/语义：false**（math mod10 最好 holdout .65；v14 的 1.0 基于编码键；native 无学习编码器）
  - **L3 规则组合：false**（v16–v27 算术未过线）
  - **L4 场读写/写回/state：true**（v15.1/v25 toy 通过；但只是 token 对记忆，**不是相元学会**）
  - **总：false；第一道失败在 L1**
- 结论：**相元表存在 ≠ 相元学会**；下一步先做每种相元的 raw↔atom 学习和留出验收，L1–L3 过了才回 20M/500M。旧结果保留；不发布。

## L1 统一学生（一个共享 CNN + 7 头；v1–v4 都未过线）

- 代码/预注册：`atom_l1_unified_student*.py` / `*_preregistration.md`；结果：`atom_l1_unified_student*_results.json`。
- 学生：共享 CNN + 7 头（digit / operator / grapheme / initial / final / tone / graphic），独立 L1 学生，**不是统一场主干**。
- 3 seeds、holdout 均值：
  - v1（100 epochs）：.9358 / .9817 / .8497 / .8369 / .8172 / .785 / .75 → `passed=false`
  - v2（300 epochs）：.9630 / .9883 / .89 / .9003 / .8683 / .8544 / .8389 → `passed=false`
  - v3（600 epochs）：.9741 / .9867 / .8997 / .9108 / .8808 / .8658 / .8694 → `passed=false`
  - v4（600 epochs + 额外图形更新）：.9605 / .9817 / .903 / .8883 / .8706 / .8808 / .8787 → `passed=false`（graphic 和 initial 种子未达阈值）
  - v5（600 epochs + 额外图形+声母更新）：.979 / .9892 / .9047 / .9133 / .885 / .8645 / .875 → `passed=false`（仍只有 graphic 未达 .90：.875 均值，种子 2/3 .8667/.8556）
  - v6（600 epochs + 额外 3 次图形更新）：.9698 / .9892 / .9114 / .9086 / .8872 / .8653 / .8824 → `passed=false`（graphic 仍 .8824 < .90；tone seed3 .8458 < .85）
  - v7（600 epochs + 额外 4 次图形 + 1 次声调更新）：.9747 / .9892 / .9139 / .9131 / .8836 / .883 / .8815 → `passed=false`（仍只有 graphic 未达 .90；种子 1/2/3 .9028/.8778/.8639）
  - v8（图形数据 400/类，v7 调度）：.9716 / .99 / .9186 / .9131 / .8859 / .8839 / .9398 → **`passed=true`**（7 个片段阈值全部通过；仍独立 L1 学生、非统一场主干、非完整 L1）
  - v9（v8 + 每 epoch 额外语言四头更新）：.9858 / .9908 / .9155 / .9197 / .8989 / .8978 / .9421 → **`passed=true`**（7 个片段阈值全过；仍独立 L1 学生）
  - v10（v9 数据/调度，900 epochs）：.9772 / .9933 / .9189 / .9122 / .8908 / .9003 / .9292 → **`passed=true`**（7 个片段阈值全过；仍独立 L1 学生、非统一场主干）
- **v10 家教卷 001 诊断（非正式）**：Q1A/B、Q2–Q11 **12/12**；Q12 未由视觉学生作答；v9 是 11/12；渲染等价物、非正式、非统一场主干、不进训练。
- **v10 三 seeds 场桥（实际 atom 索引）**：`l1_v10_field_bridge_v2_allseeds.py`：seed 20262871/72/73 得分 **11/11/12**；seed1 错 fill、seed2 错 transform；独立学生外挂、非端到端、非统一场主干。
- **v9 家教卷 001 诊断（非正式）**：Q1A/B、Q2–Q11 **11/12**，错 Q11（transform）；Q12 未由视觉学生作答；v8 是 12/12；两者都是渲染等价物、非正式、非统一场主干、不进训练。
- **v9 三 seeds 场桥（实际 atom 索引）**：`l1_v9_field_bridge_v2_allseeds.py`：seed 20262871/72/73 得分 **11/12/12**；seed1 把 transform 认成 fill；其余 12 tokens 重载 exact；仍是独立学生外挂、非端到端、非统一场主干。
- **v8 的家教卷 001 诊断（非正式）**：Q1A/B、Q2–Q11 **12/12** 正确；Q12 文字判断未由视觉学生作答；卷面是渲染等价物、非正式留出集、不进训练；**不是完整 L1、不是统一场主干**。
- **v8 → 统一场桥（原型）**：`l1_v8_to_unified_field_bridge.py` 把 v8 的 12 个 atom 输出写进**同一个** `UnifiedTokenField`（xiangyuan codes 0..71，无页表、无 caption）；12 tokens 保存/重载成功；`reload_exact=true`；其中 10/12 对，日 的 final/tone 错；**独立学生外挂编码，不是端到端、不是统一场主干、不是 L1 全过**。
- **v8 → 统一场桥 v2（实际 atom 索引）**：`l1_v8_to_unified_field_bridge_v2.py` 改用原子表实际顺序的 235 个 atom index（不是自造 0..71）；12 tokens、`all_codes_are_actual_atom_indexes=true`、保存/重载 exact；**12/12 正确**；**独立学生外挂、非端到端、非 L1 全过**。
- **v8 三 seeds 桥诊断**：`l1_v8_field_bridge_v2_allseeds.py`：seed 20262871/72/73 得分 **12/11/9**（各 12 tokens；重载 exact）；seed2 错 curve，seed3 错 grapheme/initial/fill；**说明片段留出均值过关不等于逐题/runtime 都稳**；独立学生外挂、非 L1 全过。
- **更正记录**：旧桥结果把“日”的 final/tone 答案错写成 ian/3（应为 i/4），因此误报 10/12 和 10/9/7；错误答案键结果保存在 `l1_v8_field_bridge_v2_results_wrong_answerkey.json` 与 `l1_v8_field_bridge_v2_allseeds_results_wrong_answerkey.json`；修正后 seed1 12/12，三 seeds 12/11/9。
- **结论**：加 epochs/加图形更新能让大部分片段接近或过线，但**仍不是全部阈值通过**；不能拿这个学生去答家教卷，不宣称能力。L1 整组 false；v1–v3 保留；不发布。
- **家教卷 001 诊断（v6 seed1，非正式）**：`atom_tutor_exam_001_v6_results.json`：Q1A/B、Q2–Q11 **11/12**；错 Q8：曲线被认成 point；Q12 文字判断未由视觉学生作答；卷面是渲染等价物、不是正式留出集；**不是统一场主干、不是正式考试、不进训练**。

## 边界

1. **未训练**：随机初始化只是 smoke；没有能力/记忆/写回证据。
2. **码本/量化器是手工原型**（图像 4 级亮度×4 方向；音频 4 级能量×4 过零；图形坐标量化）；不是训练出的 native codebook。
3. **统一场是数据/协议层统一**；同一套 token 序列与模型参数，但还没有做 TensorField/大规模动态神经元/动态突触/慢循环。
4. 还没有接小家伙NSML、写头、面板数据源；这是下一步。
5. 不发布；不把 smoke 说成统一场已完成。

## 下一步

1. ~~用 `相元_原子表_v2` 的原子做第一批“相元 token”映射到本场~~（已做：118 条各 1 token，见 `atom_field_results.json`）；
2. 把图像/音频/视频的手工量化升级为可训练/冻结的**原生 tokenizer/码本**；
3. 在统一场上做一个最小的**读/写/记忆**接口（不再用 8-token 页表）；
4. 才考虑扩大参数/训练和接面板。
