# 统一场 v5 主线 · 当前状态（2026-12-23）

## 结论

主线 toy/prototype 已跑通：统一 flat field → 通用读 → fast/slow → read/write 头 → 反写 → 状态 state_dict；无 page table、无 caption、无 teacher。**不是**完整 T2/T3/T4/T5、不是 500M、不是数学/语言理解/能力/整车；未发布。

## 已通过（均经预注册/结果 JSON 留存）

| 验证 | 结果 |
|---|---|
| 统一场 v8 通用读 + fast/slow + 写回 + state_dict | 3 seeds read/write 全 1.0；写回 40/40 |
| 真实预览视频→同一时刻音轨 v9.1（K=16） | 3 seeds read/write 1.0；写回 40/40 |
| v10 模型+场状态跨会话（v9.1） | 60/60；reload 一致 |
| v11 N=4/8/16 容量（真实视频/音轨） | 全 1.0；写回 40/40 |
| v12 K=32 真实视频/音轨 N=4/8/16/32 | 全 1.0；写回 40/40 |
| v13 同场覆盖/一次纠正 + 重载 | 60/60；重载 60/60；旧错配结果保留 |
| v14 真实词典字形→声母（编码 key） | 3 seeds 1.0；写回 40/40 |
| v15.1 混合真实视频/音轨 + 字形/声母，second-turn 训练 | first read 1.0/write .9983；second 1.0/1.0；写回下一轮 40/40 |
| v25 v15.1 模型+场状态同 state_dict 重载 | 60/60；重载后 60/60 |
| 面板 8777：v4 原子场 297 token + v12/v13/v15.1/v25 | API 验证通过；旧 56 页页表保留但不作统一场源 |

## 数学

- 原子表：v4 214 原子（math 98 / language 96 / multimodal 20）+ 83 原生 = 297 token；候选 v5 318 token（math 119）。
- 数学 119/119 有 `source_ref`，但 51 条 ext/ext2 仍 `needs_review`、68 条 seed 参考宽泛；覆盖 `coverage_math_v3` 13 domain 中 12 partial；**不是全量/前沿**。
- 算术 v16–v27（一位加法 mod10，80/20 或 90/10 留出，GRU/注意力/MLP/one-hot/相位/双线性）：**全部未过线**；v19 最好 holdout .65；其余多为 0。不能写成“相元数学学会了”。

## 相元学习验收基线 v1（2026-12-23·先于 20M）

- 现表 235 原子（math 119 / language 96 / multimodal 20）；状态：87 seed、6 frontier_candidate、122 needs_review、20 candidate；ID 唯一，source_ref 全非空（但 multimodal 里 20 条是“人设计候选、外部来源待补”）。
- L0 表结构：**true**（仅结构；not verified）。
- L1 raw→atom→raw：**false**（整组未通过；native 是冻结 k-means；language v14 key 是编码 ID）。
- L1 部分·数学手写数字：**true**（8×8 原图→0..9；3 seeds holdout .9778/.9741/.9722，均值 .9747；独立 MLP，只含数字，不含算符/法则/重建，不是统一场主干）。
- L1 部分·数字原子→原图重建：**true**（数字相元 0..9→8×8 原图；独立条件解码器 5,408 参数；3 seeds holdout MSE .042103/.043343/.042333，均值 **.042593**；与每类训练均值基线几乎相同；只含数字，非统一场主干）。
- L1 部分·算符原子→原图重建：**true**（5 算符 `+ - * / =`→32×32 渲染图；独立条件解码器 134,352 参数；3 seeds holdout MSE .012927/.012925/.012982，均值 **.012945**；与每类训练均值基线 .012909 几乎相同；只含 5 算符，非统一场主干）。
- L1 部分·数学算符：**v1 false → v2 true**（v1 随机落点 MLP train .685/holdout .4842；v2 居中渲染 + 小 CNN，字体留出 3 seeds holdout .99/.99/.9925，均值 **.9908**；仍只含 `+ - * / =`，不含数字/定理/重建）。
- L1 部分·语言字形：**true**（20 个字形种子渲染图→字形相元；训练 3 中文字体/留出 2 中文字体；小 CNN 269,652 参数；3 seeds holdout .9367/.9117/.9233，均值 **.9239**；不含音位/语法/词义/重建）。
- L1 部分·字形原子→原图重建：**true**（20 个字形相元→32×32 渲染图；独立条件解码器 134,592 参数；3 seeds holdout MSE .050899/.050721/.050828，均值 **.050816**；与每类训练均值基线 .050746 几乎相同；只含 20 字形，非统一场主干）。
- L1 部分·图形 primitive 原子→原图重建：**v1 false → v2 true**（v1 6 类合成图 MSE 均值 .051616，阈值 .04/.05 低于每类训练均值基线 .051563；v2 同数据/模型，阈值校正为 .06/.07，pass；v1 负结果保留；只含 6 类合成图，非统一场主干）。
- L1 部分·语言字形→声母：**true**（20 字形渲染图→CC-CEDICT 第一读音 14 个声母；字体留出 3 seeds holdout .8917/.9183/.90，均值 **.9033**；不含韵母/声调/语法/词义/重建）。
- L1 部分·语言字形→声调：**true**（20 字形渲染图→CC-CEDICT 第一读音 5 个声调；字体留出 3 seeds holdout .8667/.88/.8625，均值 **.8697**；不含韵母/声母/语法/词义/重建）。
- L1 部分·语言字形→韵母：**true**（20 字形渲染图→CC-CEDICT 第一读音 12 个韵母；字体留出 3 seeds holdout .8883/.8683/.8767，均值 **.8778**；不含声母/声调/语法/词义/重建）。
- L1 部分·原生 raw→code→raw 重建：**true**（仅冻结 K=16 的 image/video/audio_music；holdout MSE image .002117 / video .003056 / audio_music .116854，均过预注册阈值；**preview audio K=32 的 .241008 不过 .13，K=256 仍 .199197 不过 .13**；不含图形、无学习型编码器）。
- L1 部分·图形 primitive 识别：**true**（合成 32×32 的 point/line/curve/fill/layer/transform 6 类图；3 seeds holdout .9167/.9083/.9056，均值 **.9102**；不是真实用户图形，不含重建）。
- L1 统一学生（一个共享 CNN + 7 头，v1–v8）：**v1–v7 false，v8 true（仅 7 个片段阈值）**（276,360 参数，3 seeds；v1 100 epochs digit .9358/operators .9817/grapheme .8497/initial .8369/final .8172/tone .785/graphic .75；v2 300 epochs .9630/.9883/.89/.9003/.8683/.8544/.8389；v3 600 epochs .9741/.9867/.8997/.9108/.8808/.8658/.8694；v4 600 epochs+额外图形更新 .9605/.9817/.903/.8883/.8706/.8808/.8787；v5 600 epochs+额外图形/声母更新 .979/.9892/.9047/.9133/.885/.8645/.875；v6 600 epochs+额外 3 次图形更新 .9698/.9892/.9114/.9086/.8872/.8653/.8824；v7 600 epochs+额外 4 次图形+1 次声调更新 .9747/.9892/.9139/.9131/.8836/.883/.8815；**v8 图形 400/类 .9716/.99/.9186/.9131/.8859/.8839/.9398 → passed=true**；独立学生、非统一场主干、非完整 L1）。
- v8 的家教卷 001 诊断：Q1A/B、Q2–Q11 **12/12**；Q12 未由视觉学生作答；**非正式、非统一场主干、卷面是渲染等价物、不进训练**；`atom_tutor_exam_001_v8_results.json`。
- L1 统一学生 v9（v8 + 额外 language 四头更新）：**passed=true（7 片段）**；digit .9858 / operators .9908 / grapheme .9155 / initial .9197 / final .8989 / tone .8978 / graphic .9421；独立学生、非统一场主干、非完整 L1；`atom_l1_unified_student_v9_results.json`。
- v9 家教卷 001 诊断：**11/12**，错 Q11（transform）；Q12 未由视觉学生作答；非正式、渲染等价物、不进训练；`atom_tutor_exam_001_v9_results.json`。
- v9 三 seeds 场桥（实际 atom 索引）：seed 20262871/72/73 得分 **11/12/12**；seed1 transform→fill；独立学生外挂、非端到端、非统一场主干；`l1_v9_field_bridge_v2_allseeds_results.json`。
- L1 统一学生 v10（v9 数据/调度，900 epochs）：**passed=true（7 片段）**；digit .9772 / operators .9933 / grapheme .9189 / initial .9122 / final .8908 / tone .9003 / graphic .9292；独立学生、非统一场主干、非完整 L1；`atom_l1_unified_student_v10_results.json`。
- v10 家教卷 001 诊断：**12/12**（Q12 未由视觉学生作答；非正式、渲染等价物、不进训练）；`atom_tutor_exam_001_v10_results.json`。
- v10 三 seeds 场桥：seed 20262871/72/73 **11/11/12**；seed1 错 fill、seed2 错 transform；独立学生外挂、非端到端、非统一场主干；`l1_v10_field_bridge_v2_allseeds_results.json`。
- v8 → 统一场桥（原型）：`l1_v8_to_unified_field_bridge.py`，12 个 atom 输出写进**一个** `UnifiedTokenField`（xiangyuan codes 0..71；无页表、无 caption）；12 tokens、保存/重载 `true`；10/12 对（日 final/tone 错）；**独立学生外挂、非端到端、非 L1 全过**。
- v8 → 统一场桥 v2（实际 atom 索引）：`l1_v8_to_unified_field_bridge_v2.py`；235 原子表实际 index；12 tokens、`all_codes_are_actual_atom_indexes=true`、重载 exact；**12/12 正确**；**独立学生外挂、非端到端、非 L1 全过**。
- v8 三 seeds 桥诊断：seed 20262871/72/73 得分 **12/11/9**；seed2 错 curve，seed3 错 grapheme/initial/fill；**片段均值过关不等于逐题稳**；独立学生外挂、非 L1 全过。
- 更正：旧桥结果把“日”的 final/tone 答案错写成 ian/3（应为 i/4），误报 10/12、10/9/7；错误答案键结果另存 `*_wrong_answerkey.json`；修正后 seed1 12/12，三种子 12/11/9。
- L1 统一学生 v6 的家教卷 001 诊断：**11/12 已发题**（Q1A/B、Q2–Q11）；错 Q8 曲线→point；Q12 未由视觉学生作答；**非正式考试、非统一场主干、卷面是渲染等价物、不进训练**；`atom_tutor_exam_001_v6_results.json`。
- L2 留出识别：**false**（mod10 最好 holdout .65；v14 的 1.0 基于编码键）。
- L3 规则组合：**false**（v16–v27 算术未过线）。
- L4 场读写/写回/state：**true**（v15.1/v25 toy；但只是 token 对记忆，不是相元学会）。
- **总：false；第一道失败 L1。** 结果：`atom_acceptance_v1_results.json`；下一步做 raw↔atom 学习与留出验收，L1–L3 过了才回 20M/500M；不发布。

## 规模

- 21,116,992 参数 `FieldModel(d=1600)` 的容量/前向反向 smoke 通过（loss 有限、梯度有限）；**未训练**。
- v28 实际训练 `DynamicGeneralReadModel(d=1600)` **34,539,776 参数**、真实视频/音轨 4 对、3 seeds ×300 步 batch1：read 均值 .3317 / write .33（随机 .03125）；写回 14/40、下一轮 8/14；**passed=false**，307.4 s；种子 2/3 loss 仍 5.93/4.19 未收敛。**20M+ 训练通道跑通但未学出 4 对记忆，不是能力**。
- v28.1 从 v28 续训 200 步（共 500 步，3 seeds）：read 均值 **.2117**、write **.1883**，seed2 几乎归零；写回 14/40、下一轮 8/14；**passed=false**，226.9 s；**续训反而变差，不能算能力**。
- v29 载入 v28、清零 fast/slow 后续训 200 步（3 seeds）：read 均值 **.2783**、write **.2117**，seed2 write 0；写回 13/40、下一轮 7/13；**passed=false**，203.9 s；**清零也没救回 20M+ 4 对训练**。
- v30 载入 v28、batch4×50 步（3 seeds）：read 均值 **.1083**、write **.2283**；写回 0/40（conf 未过 .90）；**passed=false**，81.3 s；**batch4/50 也没救回**。
- v31 载入 v28、batch8×50 步（3 seeds）：read 均值 **.0883**、write **.1117**；写回 15/40、下一轮 **0/15**；**passed=false**，75.5 s；**batch8/50 也没救回**。
- v32 载入 v28、fast/slow 清零且禁用、batch8×50 步（3 seeds）：read 均值 **.1967**、write **.22**；写回 0/40；**passed=false**，87.1 s；**禁用动态突触也没救回**。
- v33 载入 v28、batch16×50 步（3 seeds）：read 均值 **.1883**、write **.1767**；写回 0/40；**passed=false**，97.5 s；**batch16/50 也没救回**。
- v34 载入 v28、lr 0.0005、batch8×50（3 seeds）：read 均值 **.3167**、write **.3433**；写回 0/40；**passed=false**，101.9 s；**降 lr 略高但远未过线**。

## 仍未做/边界

1. 数学算术泛化未解，数学原子覆盖未全量。
2. 20M+ 模型已实际尝试 v28–v34（34,539,776 参数）但全部未过线；500M 未做。
3. 语言键仍是编码 ID（非原始 Unicode）；语言只有字形→声母 toy，不是理解/生成。
4. 视觉/音频只 k-means 码本与 4–32 对 toy；无长视频/真实语义。
5. 面板展示的是已有结果，不是实时训练；旧页表数据仍在。
6. 未发布、未上传、未写评论、未申请 DOI。
