# 必学课程 · 规则场清单 v0（2026-12-24）

> **注意：这是“规则场/课程”清单，不是 v5 的统一 token 场。** 规则场是外部要学的课程/世界（提供感知+接触+反馈）；统一 token 场是模型内部的表征/读写场。两者不能混用，也不能互相冒充。

> 规则场按必学课程建，不是只有 `RealRuleField` 的 5×5 push/fall 物理 toy。
> 每域用**原生单位/原生规则**进统一场；文字只作索引/说明，不替代原生表征。
> 本表是清单/缺口，不是“已建成”。`RealRuleField` 只列在物理/接触子场。

## 清单

| 课程域 | 原生单位 | 原生规则/候选 | 现有文件/证据 | 状态/缺口 |
|---|---|---|---|---|
| **语言文字** | 字形、音位（声母/韵母/声调）、词/义项（待拆）、句法单位（待拆） | 音系 66 条候选（needs_review）；语言 atom 规则 10 条（5 needs_review） | `../相元_原子表_v2/language_atoms.jsonl`、`language_feed_v0/`（CC-CEDICT 125,621 条、散文 27,793 行、诗词 7,703 行、音系 66）、`language_feed_ntp_results.json` | 部分：feed 已接入、候选已有；**句法/语义/修辞/格律规则未拆/未审**，不是相元 |
| **数学/逻辑** | 数字、算符、符号、定义/定理/方程候选 | 129 条 math atom（含 10 条 ext3 新候选）；13 领域覆盖台账 | `../相元_原子表_v2/math_atoms*.jsonl`、`coverage_math_v4.json`、`validate_atoms_full.py` | 部分/种子：**不是全量到前沿**；source 行级 verified=0；逻辑证明论/模型论未铺 |
| **图片/图形** | 图像 patch、luma、edge、hue、contrast；graphic primitive（point/line/curve/fill/layer/transform） | 图片项目 v1：raw 32×32 + reveal/occlude/move/recolor 动作 + 世界反馈 + snapshot/counterfactual replay | `../相元_原子表_v2/multimodal_atoms.jsonl`、`image_interaction_field_v1.py`、`image_shape_rule_v0.py`（负结果） | **相元可得场级检查 6/6 通过**（可观测/可接触/可反馈/可反事实重放已建）；**未训练、未写权重、未组合验证，不是相元**；旧 shape 标签分类作废 |
| **音乐** | 4 条 primitive 候选（pitch/onset/duration/timbre）+ 4 条规则候选（octave/interval/beat/scale）；music_cards VQ tokens 0–7 | 乐理规则候选已列但未审；八度等价有最小 raw-audio 测试 | `../相元_原子表_v2/music_atoms.jsonl`、`music_field_forward_v0.py`、`music_octave_field_v0.py` | music native tokens 已进 flat field forward smoke（56 tokens）；**八度等价测试 v0 full .710 → v1 .858 vs zero_audio .530 / shuffled .473**（3 seeds；不是相元）；其余乐理规则未学；来源待核 |
| **视频** | 帧、motion、cut、audio_track；video patch codebook | 镜头/剪辑/蒙太奇/视听语言（**未拆**） | `../相元_原子表_v2/multimodal_atoms.jsonl`、`native_vq_real_video*.py`、`field_v12_video_codebook.npz` | 原生单位/码本有 toy；**视频规则未建** |
| **编程/其他** | 未列 | 未列 | 无 | **未开始** |
| **物理/接触子场** | 原始 RGB、动作/接触、世界事件 | RealRuleField 的 push/block/support/gravity（8 条候选来自手写感知+符号归纳） | `real_rule_field_v0.py`、`real_rule_summary_v0.py`、`raw_field_contact_v0/v1/v2.py` | **只是物理子场 toy**；raw-field v2 full .901 但 no_action .871（动作无贡献）；不是完整规则场 |

## 当前结论

1. **语言、数学、图片、图形、音频/视频有原生单位/候选/码本；音乐还没进统一场和 atom 表**；规则（句法/修辞/乐理/构图/镜头/剪辑等）大多未拆、未审、未学。
2. 249/249 原子表结构校验通过 ≠ 相元完成；source 行级 verified 仍 0。
3. 物理子场（RealRuleField）不能代表整个规则场；`raw_field_contact` 仍是弱尝试，不是相元。
4. 下一阶段按课程逐域：**原生单位 → 原生规则候选 → 进统一场 → 留出/干预验收**；失败保留，不发布、不吹。

## 关联

- 方向红线：`README.md` / `STATUS.md`
- 当前主线计划：`real_rule_field_plan.md`
- 论文：`paper_xiangyuan_definition_learning_v0.md` §2/§8、主论文 §45.4
