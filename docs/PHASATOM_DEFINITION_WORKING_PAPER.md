# 相元：定义、环境反馈学习与当前证据（工作稿 v0）

日期：2026-12-24
状态：**论文工作稿 / 报告用草稿，不是投稿版，不是论文包，不发布。**
一句话：**相元 = 在具有真实规律规则的场里，由（感知 + 接触 + 反馈）的轨迹经慢循环总结出的、不可再分割的基本规律/规则。**

> **口径清洗（2026-12-24，用户纠偏）**：本稿中所有 `L1 token-field read/write toy`、`crossmodal_field_add`、事件读出、shared-head、slow ΔW/长剪等，都是 **token/readout/retrieval toy**，不是“场里学相元”，不是 L1，不是 v5 统一场主干。它们只保留为 toy 与负结果。真正要求的“原始感知 + 接触/动作 + 世界反馈放进场，由慢循环学不可再分规则”目前**尚未做到**；不得拿 token 分类/readout 冒充。静态相元与后天相元无处可写的问题见 §8。

---

## 1. 问题

当前 L1 原型做的是“字形→声调/声母/韵母/图形”等**标签映射**：相元表是手写的，模型权重学的是分类映射，`UnifiedTokenField` 只是 token 序列容器。这不算“学会相元”。

需要把“相元”与“标签/类别/策略”分开，并给出可以**从环境反馈学**、可以**检验**的定义。

## 2. 定义

### 2.1 强定义（用户口径）
相元是**不可再分割的基本定理、基本法则、基本规律、基本规则**。
数字、算符、最小差异是“最小按键”；复合规则、课程、整篇知识、案例、策略都不算相元。

用户 2026-12-24 补一句：**token 是拿来说的，梵姆子是拿来用的**。词元（token）是对世界的指称/描述，拿来交流；梵姆子（相元）是能直接上场运算/生成的基本规则，拿来用；两者不是同义换皮。

### 2.2 操作定义（学习口径）
在一个具有**真实规律规则**的场 \(E\) 中，agent 经历轨迹
\[
\tau = \{(o_t, a_t, f_t, o_{t+1})\}_{t=1}^{T},
\]
其中 \(o\) 是感知（raw observation）、\(a\) 是接触/动作、\(f\) 是世界的接触反馈（位移/阻挡/下落/支撑，不是奖励表）。

慢循环总结器输出候选规则 \(r = (\phi \rightarrow \psi)\)：
- \(\phi\)：场中可观测/可干预的条件；
- \(\psi\)：世界后果或约束。

**候选规则只有在满足以下条件后才升级为“相元候选”**：
1. **不可再分**：去掉任一条件，规律不再成立；
2. **不变性**：换位置、换对象身份、换场景仍成立；
3. **可干预**：只改一个条件，预测的后果跟着改；
4. **可组合**：在组合场景中仍能推出后果；
5. **反馈接地**：来自世界事件/变化，不是标签或奖励表。

**当前阶段：候选规律 ≠ 相元。** 未通过全部检验的，只叫候选规律。

### 2.3 相元可得性：训练依赖的交互截面（用户 2026-12-24 给出）

> “在一个规则场里，相元可得：指相对于某个观察者/智能体，在规则场 \(\mathcal{F}_{\mathcal{R}}\) 中存在一个可观测、可接触、可反馈、可反事实重放的交互截面，使它能够把该场的最小规则核压缩出来、写进记忆/权重，并用于组合与验证。”

这不是替换 2.1 的相元定义，而是**训练依赖**：

- **可观测**：场的最小规则核必须能从感知中看到（原始观测，不是标签/文字摘要）；
- **可接触**：agent 能对场施加动作/干预；
- **可反馈**：动作后果以世界变化返回；
- **可反事实重放**：能只改一个条件重放/重问“如果当时不这样会怎样”；
- **可压缩/可写/可用**：据此把最小规则核写进记忆/权重，并用于组合与验证；
- **相对观察者**：截面是相对于该 agent 的；同一个场对不同观察者未必自动“可得”。

**训练含义**：按模态拆课程项目规则场时，每个课程项目必须提供这样的交互截面；没有这个截面，只有 feed/标签/描述，就不能声称在学相元。当前 raw-field 的 event 任务和音乐八度测试都还没有满足“可反事实重放 + 写进权重”的完整训练依赖。

## 3. 学习框架

### 3.1 场
- **RealRuleField v0**：确定性小场；规则：重块推不动、轻块可推、被挡则不动、无支撑下落、堆叠/agent 可作支撑、块数量守恒。
- 观测：raw RGB `[48, 40, 3]`；不提供重量/位置/支撑标签。
- 接触：agent 的移动、推；接触反馈来自世界变化（`moved` / `blocked` / `blocked_heavy` / `pushed` / `fall`）。
- 没有奖励表；没有目标分类；没有“相元名”标签。

### 3.2 快/慢循环（目标架构）
- 快循环：\(h_t = \text{Update}(h_{t-1}, E(o_t), a_t)\)，策略 \(a_t \sim \pi(h_t)\)，世界返回 \(o_{t+1}, f_t\)。
- 写回：把接触后的观测/反馈写回统一场。
- 慢循环：回放轨迹 \(\tau\)，由 Summary 归纳候选规则，送干预/迁移检验；通过后才固化。
- `state_dict`：快/慢状态进可保存状态；写头可微，不用脚本伪造输出。

### 3.3 本工作稿的“总结器 v0”
当前实现是**符号规则归纳**，不是神经网络：
- 手写像素分割读出 agent / 轻块 / 重块 / 朝向（**不是学习到的视觉**）；
- 用轨迹统计 + 纯规则筛选，归纳 push / move / 支撑 / 下落规则；
- 支撑用**支撑链追到根**（floor / agent / none），不是只看正下方一格；
- 所有规则在留出 seeds 上测试，并用 `set_state` 做干预。

## 4. 当前证据（2026-12-24）

### 4.1 RealRuleField v0
- 6 条规则检查全过：重块推不动、轻块可推、无支撑下落、堆叠支撑、agent 支撑/离开后下落、块数量守恒。
- 观测 `[48,40,3]`；随机 20 局事件：moved 497、blocked 155、no_block 140、blocked_heavy 6、pushed 2。

### 4.2 慢循环总结器 v0
训练：300 局随机（12000 transition）+ 80 局程序化自动课程（12080 总 transition；随机列、随机左右、上层随机轻/重，无手写固定坐标）；留出 40 局随机（1600 transition）+ 40 局自动课程（40 transition）：
- 归纳 **8 条纯规则**：
  - push 4：front=none→no_block；front=heavy→blocked_heavy；light+free→pushed；light+blocked→blocked
  - fall 3：根支撑=floor→不落；根支撑=agent→不落；根支撑=none→落
  - 组合规则 1：`support_removed_by_push=true → 下落`
- 覆盖样本上测试：push 327 条 acc 1.0；非 push fall 2546 条 acc 1.0；随机留出中支撑移除样本仅 1 条 acc 1.0；自动课程留出 40 条 acc 1.0。
- 干预：heavy_push、light_push_free、no_block、unsupported_fall、stack_support、push_support_removed 全部命中。
- **重要限制**：支撑移除规则来自**程序化课程模板 + 推的接触探针**，不是纯自主探索发现的；随机 300 局不足以覆盖这个组合。自动课程覆盖了上层轻/重（含同重量堆叠）和左右两侧，但仍是模板出题，不是好奇心自发发现。

### 4.2b 覆盖驱动自动出题 v0
`real_rule_auto_curriculum_v0.py`：目标列表/先修图是手写的（curriculum metadata），但坐标随机生成；scheduler 每次选“先修已满足且覆盖最低”的目标，160 局训练 / 80 局测试：
- 9 个目标全部被覆盖（含 `stack_support_removed`、`agent_stable`、`agent_support_fall`、`stable_floor` 等），训练/测试各目标约 8–18 / 8–9 条；
- 规则 8 条：push 4、fall 4（root=agent/floor/none + `support_removed_by_push`）；
- 测试覆盖内：push 45 条 acc 1.0；fall 35 条 acc 1.0；support_removed 9 条 acc 1.0；6 个干预命中。
- **限制**：目标列表和先修图是手写的，scheduler 只是按覆盖自动选目标；**不是自主探索发现**；感知仍是手写像素；没有接神经场/慢循环。

### 4.2c 特征键自动目标发现 v0
`real_rule_coverage_auto_v0.py`：不再手写 lesson 目标名；目标键由特征域自动组合生成（push front×beyond、fall root、removed weight，共 11 个）；
用 6000 条随机 transfer 建池并按特征键分桶，scheduler 每次抽“覆盖最低”的键对应的记录（240 条训练），新种子的 600 条测试：
- 10/11 目标键在池中出现；缺的是 `('push','none',true)`（无前块时 beyond 无意义，属特征域冗余）；
- 调度后 10 个键各 24 条；
- 归纳 8 条纯规则：push 4、fall 4（root=none、root=floor、root=agent、support_removed_by_push）；
- 测试覆盖内：push 325 条 acc 1.0；fall 465 条 acc 0.994；support_removed 261 条 acc 1.0；6 个干预命中（unsupported_fall rule=true、stack=false、push_support_removed=true）。
- 关键处理：fall 静态规则只用单块样本，避免同重量多块“谁在下落”的匹配歧义；支撑移除仍用双块样本；块下落用最近同重量块匹配。
- **限制**：目标键来自手写特征域组合，不是无先验的自主发现；`('push','none',true)` 是不可达冗余键；fall 测试还有约 0.6% 错分；感知仍手写；无神经场/慢循环。

### 4.2d 候选规则 → 统一场的存储桥（forward smoke）
`rule_field_bridge_v0.py`：把 8 条候选规则各写成一个 `xiangyuan` modality 的 `candidate_rule` token（code 240..247；这些 code 未在原子表中，不是已验证相元），放进**同一个** `UnifiedTokenField`：
- 8 个 token、全部 `xiangyuan`、`single_field=true`、`page_table=false`；field JSON 保存/重载完全一致；
- `FieldModel(vocab_size=1792,d=64)`（256,576 参数）forward 输出 `[1,8,1792]`；`state_dict` 保存/重载输出完全一致；
- 没有训练；候选规则仍是一 token/条目的**存储桥**，没有把谓词/后果结构展开成 token，也没有 fast/slow 循环。
- **注意**：这是把候选规则写进统一场的接口验证，不是“相元已学进权重/NSML”。FieldModel 是随机初始化的，未训练。

**v1 结构化桥（`rule_field_bridge_v1.py`）**：把每条规则展开成多个 `candidate_symbol` token（56 tokens / 8 条规则；字段 FRONT/BEYOND/THEN/TRUE/FALSE/ROOT 等），仍是同一个 `UnifiedTokenField`；field 保存/重载一致；`FieldModel` forward `[1,56,1792]`；`state_dict` 保存/重载完全一致。代码用未用的 xiangyuan code 235..255 做符号表，仍是候选语法符号、不是已验证原子；无训练。它解决了“一 token/规则”丢结构的问题，但还没有把图像/音频放进同一场，也没有快/慢循环或写回权重。

**v2 图像 + 规则同场（`rule_field_bridge_v2.py`）**：RealRuleField 一幅 raw 48×40×3 图用**数据拟合的 k-means 4×4 灰度 patch 码本**（k=16，24000 个 patch 向量，MSE 0.00806）编码成 **120 个 `image/vq_patch` token**，再拼上 56 个 `candidate_symbol` token，合计 **176 tokens** 在同一个 `UnifiedTokenField`：`image=120`、`xiangyuan=56`、`single_field=true`、`page_table=false`；field 保存/重载一致；`FieldModel` forward `[1,176,1792]`；`state_dict` 往返完全一致。**明确限制**：k-means 不是神经 VQ；只放了一幅观测图，没有动作/音频/视频；候选 code 不是原子；没有训练、慢循环或写回权重。

**v0 快/慢记忆表面（`rule_field_fastslow_v0.py`）**：在 v2 的 176-token 场上，用 `FieldModel` 编码取均值向量 `[64]`，写入 `fast[64,64]` / `slow[64,64]` 两个 buffer（eta_fast=0.2，eta_slow=0.02）。一次写入后 fast 范数 1.606、slow 0.1606、差值 1.4457；`state_dict` 只含 fast/slow，保存/重载完全一致。**限制**：没有训练、没有回放/ΔW/长剪，FieldModel 随机初始化；这只是快慢状态接口的存储验证，不是学到的突触。

**v0 快/慢回路机制（`rule_field_fastslow_loop_v0.py`）**：在同一个 v2 场上做 3 次在线写（fast/slow），再用 replay buffer（3 条）做一次慢回放，并做阈值 0.005 的长剪：
- fast 范数 3.919；slow 回放前 0.472 → 回放后 1.550；`delta=fast-slow` 范数 2.369；
- 长剪清掉 slow 的 1211 个条目，slow 稀疏度 0.2957；
- `state_dict` 保存/重载完全一致。
**限制**：3 次写和 3 次回放用的是同一条 field 均值向量（不是多样轨迹）；FieldModel 随机、无训练；没有真正的 ΔW 学习，也没有长期记忆效果验证；机制 smoke 而已。

**v1 三观测快/慢回路（`rule_field_fastslow_loop_v1.py`）**：3 个不同的 RealRuleField raw 观测各编码为 176 tokens（120 image + 56 candidate symbols），用同一 k-means 码本（MSE 0.00792）和同一随机 FieldModel 编码；3 次在线写 + replay + 长剪：
- fast 范数 3.888；slow 回放前 0.469 → 回放后 1.538；delta 范数 2.350；清掉 slow 1290 项，稀疏度 0.3149；field/state 往返一致。
- **修正与负面诊断**：早先 v1 用 `reset()` 取帧，板面几乎相同；改成 `collect_images` 随机步进后仍两两 cosine 0.999935 / 0.999999 / 0.999941，随机 FieldModel 仍几乎分辨不了不同观测；所以这仍只是机制 smoke，不是多样记忆或学习。

**v0 自监督 next-token 训练（`field_learn_train_v0.py`）**：200 个 train field / 40 个 test field，每个 176 tokens；用随机步进的不同观测（不是 reset-only）；FieldModel 3 epoch next-token CE：
- train loss 5.419 → 2.681 → 1.512；test next-token loss 1.258；
- 但均值向量两两 cosine：训练前 **0.999884** → 训练后 **0.999997**；图像切片也从 0.999896 → 0.999995，仍然坍缩；
- 结论：next-token loss 下降不等于模型区分了不同观测；当前主干 + 均值读出的编码仍几乎退化为共享规则项。这个负结果保留，不能拿训练损失当“学会相元”的证据。

**v0 自监督对比学习（`field_contrastive_v0.py`）**：200 个 train field / 40 个 test field，每个 176 tokens；同一 FieldModel + 可微 attention readout，图像 token 随机 mask 20% 生成两视图，InfoNCE（无人工标签、实例判别）训练 10 epoch：
- train loss 2.720 → 2.470；
- 测试集 top-1 最近邻 **0.95 → 1.00**；均值 off-diagonal cosine **0.999966 → 0.8493**；
- 这说明之前“均值 cos≈1”的坍缩可以靠**训练目标/读出头**解决，不是图像 token 没差异；但实例判别不是相元学习，attention readout 仍是连续向量，没有语义类别/原子，也没有慢循环写回。
- 注意：模型 256,641 参数；仍只做图像 + 候选规则，没接快/慢循环或权重写回；不主张 AGI/大模型。

**v0/v1 对比编码器 + 快/慢回路（`field_contrastive_fastslow_v0.py` / `_v1.py`）—作废控制**：这两个脚本加载在 240 帧上训练的对比编码器，却用 3 帧重新拟合 k-means 码本，**码本不匹配**，因此 cosine 0.999、有效秩 1.108 等结果无效；文件保留不删，结果不作为结论。

**v2 修正（`field_contrastive_fastslow_v2.py`）**：使用 `field_contrastive_v1.pt`（随机状态观测训练），并重新拟合**训练时同一 240 帧码本**；编码 3 个不同观测（176-token 字段），3 次在线写 + replay + 长剪：
- 两两 cosine **0.387 / 0.093 / 0.706**，3 个观测 top-1 检索 1.0；
- fast 范数 0.347；slow 0.0408 → 0.134；delta 范数 0.214；
- slow 前三个奇异值 **0.120 / 0.0579 / 0.0151**，有效秩 **2.353**；长剪清掉 3986 项，稀疏度 0.973；state_dict 往返一致。
- 这是目前第一次看到 slow 保留多于一个方向；但只有 3 个观测，无新训练、无动作/反馈序列、无原子；仍是机制 smoke，不是相元或长期记忆。

**v0 slow 容量随观测数（`field_slow_capacity_v0.py`）**：用对比 v1 编码器 + 同一 240 帧码本，分别取 3/5/10/20/40 个不同观测做在线写 + replay + 长剪：
- slow 有效秩：**2.35 → 2.48 → 2.74 → 3.36 → 3.67**；随观测数上升但远小于观测数（40→3.67），呈亚线性；
- 长剪后稀疏度：0.973 → 0.870 → 0.675 → 0.613 → 0.560；
- 40 观测时 slow 前五奇异值 0.470 / 0.240 / 0.163 / 0.040 / 0.013；state_dict 往返一致。
- 说明共享 64×64 slow 矩阵能保留更多方向，但容量/干扰明显受限；没有新训练、无动作/反馈序列、无原子；不能当长期记忆。

**v0 秩诊断（`field_slow_rank_diag_v0.py`，40 观测）**：对比编码器 40 条向量的有效秩 **8.78**；同一批向量的 slow 矩阵在长剪前有效秩 **3.67**，明显低于输入；长剪后有效秩被算成 **17.29**，是因为大量条目被清零、奇异值分布变平，**不能当作容量上升**。说明 slow 确实在干扰/压缩，输入本身也并非 40 维（8.78）；但长剪后的有效秩指标不可直接比较。没有新训练、无标签、无动作/反馈；仍非相元/长期记忆。

**v0 去均值（centering）对比（`field_slow_centered_v0.py`，40 观测）**：
- raw：平均 pair cosine 0.455；输入有效秩 8.78 / stable rank 1.90；slow（剪前）有效秩 3.67 / stable rank 1.39；剪后有效秩 17.29（清零伪高） / stable rank 1.42；稀疏度 0.560。
- centered：平均 pair cosine −0.014；输入有效秩 10.58 / stable rank 2.47；slow（剪前）有效秩 4.33 / stable rank 1.68；剪后有效秩 16.69 / stable rank 1.65；稀疏度 0.623。
- 去均值去掉公共方向后，输入和 slow 的秩都有提升（slow 有效秩 3.67→4.33，stable rank 1.39→1.68），但仍远低于观测数；剪后有效秩的跳升仍是稀疏化伪影，不能当容量。没有新训练、无标签、无动作/反馈；未达到相元/长期记忆。

**v0 白化对比（`field_slow_whiten_v0.py`，40 观测）**：raw / centered / PCA-whitened（对 batch 协方差无监督白化，transductive，无标签）：
- 输入有效秩 8.78 / 10.58 / **36.21**；stable rank 1.90 / 2.47 / **20.16**；
- slow 剪前有效秩 3.67 / 4.33 / **29.06**；stable rank 1.39 / 1.68 / **7.26**；
- 白化 slow 前五奇异值 0.0698 / 0.0582 / 0.0552 / 0.0537 / 0.0507；
- 长剪后白化 slow stable rank 11.26，稀疏度 0.965（剪掉 3954 项）；raw/centered 稀疏度 0.560/0.623。
- **判断**：白化能显著增加独立方向，slow 不再只保 4 个方向；但白化用了整批协方差（transductive，非训练/非因果），长剪几乎清空 96.5%，没有新训练、无标签、无动作/反馈，仍只是机制验证，不是相元/长期记忆。

**v0 在线白化（`field_slow_online_whiten_v0.py`，40 观测，因果）**：在线白化只用当前向量之前的观测更新均值/协方差（当前向量不参与自身白化），不用整批未来信息；raw/centered/online/batch 对比：
- 输入有效秩 8.78 / 10.58 / **17.02** / 35.00；stable rank 1.90 / 2.47 / **4.22** / 19.05；
- slow 剪前有效秩 3.67 / 4.33 / **8.88** / 27.78；stable rank 1.39 / 1.68 / **2.72** / 8.94；
- 在线白化明显优于 raw/centered，但远不如批量白化（批量用了未来全批统计，不可比）；
- 这是因果在线归一化机制，未训练、无标签、无动作/反馈；仍是机制验证，不是相元/长期记忆。

**v0 在线状态 state_dict（`field_online_state_v0.py`，40 观测）**：把因果均值/协方差（m2/n）+ fast/slow 放进同一个 `nn.Module`：
- `state_dict` 键：`fast, m2, mean, n, slow`；40 次写入后 `n=40`；
- fast 范数 0.435；slow 范数 0.166；slow 有效秩 19.73 / stable rank 2.45；前五奇异值 0.106 / 0.0683 / 0.0530 / 0.0456 / 0.0396；长剪清 3776 项，稀疏度 0.9219；
- 对最后 10 个 held-out 观测做冻结白化（不更新），平均 pair cosine −0.0477；`state_dict` 保存/重载所有键完全一致。
- 限制：没有训练、无标签、无动作/反馈；held-out 只验证冻结归一化，不是检索/泛化；仍非相元。

**v0 冻结在线状态的检索（`field_online_retrieval_v0.py`，40 keys）**：
- 初版把后 10 个未见观测当 query，但这些观测不在 key 里，没有正确类目，top-1=0 **无效**；已改成“同一字段的增强视图当 query”的实例检索。
- 修正后：raw top-1 **0.40**；frozen online-white top-1 **0.325**；mean query-key cosine **0.341 → 0.114**。
- 冻结白化降低了相似度，但**没有提升 top-1**，反而略差；说明在线白化到目前只改善方向数，不改善检索；没有训练、无标签、无动作/反馈。

**v0 读出方式对比（`field_online_readout_v0.py`，40 个实例，增强视图 query）**：
- raw cosine top-1 **0.40**；
- frozen online-white cosine top-1 **0.325**；
- fast bilinear `qᵀ fast k` top-1 **0.15**；
- slow bilinear `qᵀ slow k` top-1 **0.35**；
- 没有一种读出超过 raw；slow 只比白化 cosine 好一点，仍低于 raw；fast 最差。没有训练、无标签、无动作/反馈；这不是相元或长期记忆。

**v0 轨迹场（`rule_field_trajectory_v0.py`）**：一段 3 步 RealRuleField 轨迹的全部内容进同一个 `UnifiedTokenField`：480 image tokens（4 幅观测×120）、6 个控制 token（3 action + 3 feedback，放在未使用的 text modality code 0..4 / 20..25，是**控制符号不是语言**）、56 candidate symbols；合计 **542 tokens**，`single_field=true`、`page_table=false`；field 保存/重载一致；`FieldModel` forward `[1,542,1792]`；`state_dict` 往返一致。**限制**：控制 token 借用 text 通道且是手工符号；没有训练/慢循环；没有音频/视频；候选符号不是原子；这不代表算子②能读会动作序列。

**v0 轨迹反馈预测（`field_trajectory_event_v0.py`）**：240 段 3 步 RealRuleField 轨迹，每段编码为 422 tokens（360 image + 6 text 控制 + 56 候选符号）；`FieldModel` 8 epoch 下一位 feedback token 预测（用世界反馈 token，不是奖励/人工标签）：
- train loss **5.091 → 0.605**；test feedback loss **0.603**；
- test feedback token accuracy **0.7833**（第 1/2/3 步：0.700 / 0.825 / 0.825）；
- 事件分布：moved 435、blocked 158、blocked_heavy 6、pushed 4、no_block 117、fall 0；fall 完全没有样本，pushed/blocked_heavy 极少；
- 没有慢循环、没有 delta/写回；控制 token 借用 text 通道，候选符号不是原子；没有音频/视频；不能拿 0.783 当相元或 L1。
- 这至少说明：动作/反馈 token 能进同一个场，并支持一个可训练的下一位反馈预测头；但预测的是反馈符号，不是物理规则主干的完整世界模型。

**v1 均衡全事件预测（`field_trajectory_event_v1.py`）**：8 个课程场景 × 30 = 240 个一步 field（每个 178 tokens：120 image + 1 action + 1 feedback + 56 规则符号），事件完整编码（含 `moved+fall`、`pushed+fall`）：
- 事件计数：moved 30、blocked 30、blocked_heavy 30、pushed 30、no_block 30、moved+fall 60、pushed+fall 30；
- train loss 6.110 → 1.281；test loss 1.423；**test accuracy 0.25**（7 类，chance≈0.143）；
- **修正**：v0 的 0.783 是在高度不均衡事件流上测的（moved 435/720、fall=0），不能和 v1 直接比；v1 说明均衡后模型预测很弱，不能当学到物理规则；
- 无慢循环、无动作序列主干；控制 token 在 text 通道；候选符号不是原子；不主张 L1/相元。

**v0 事件预测消融（`field_trajectory_event_ablation_v0.py`）**：均衡 240 场景，8 epoch，比较 full / no_rules / no_image / shuffle_labels：
- full：178 tokens，test loss 1.133，acc **0.425**；
- no_rules：122 tokens，loss 1.133，acc **0.425**（与 full 完全相同；规则符号在 feedback 之后，GRU 因果，对动作位置无影响）；
- no_image：58 tokens（只有 action/feedback/规则），loss 1.089，acc **0.425**（**去掉图像也不掉点**）；
- shuffle_labels：acc 0.175（接近 7 类 chance）。
- 诊断：模型只靠 action token 就能到 0.425，图像 token 没有被用上，规则 token 也不贡献；full 的 0.425 不是“学会了看环境”。没有慢循环、无标签/奖励外的监督；不是 L1/相元。

**v0 事件读出探针（`field_event_probe_v0.py`）**：240 个均衡场景，对比编码器（冻结）场向量 / action one-hot / 两者拼接，训练小 MLP 预测世界反馈事件：
- action-only test acc **0.225**；
- image-only（64 维场向量）test acc **0.950**；
- field + action 拼接 test acc **1.000**。
- 说明：图像/场向量里**确实有事件信息**，此前 FieldModel 事件预测 0.425 且 no_image 不掉点，是主干/读出没有利用图像，而不是数据没信息；但探针本身是用世界反馈事件做监督（非人工语义标签），且只有 240 场景，不是相元/L1。

**v0 主干可微读出（`field_event_readout_v0.py`）**：把事件读出从外部 MLP 移到 FieldModel 内部，用可微 attention pooling 读整场；输入**不含 feedback token**（零泄漏），事件来自世界反馈；240 个均衡场景，30 epoch：
- full（177 tokens：120 image + action + 56 规则符号）：test acc **1.000**，test loss 0.012；
- no_image（57 tokens：action + 规则）：test acc **0.25**，test loss 1.388；
- no_rules（121 tokens：image + action）：test acc **1.000**，test loss 0.048。
- 说明：之前 0.425 且 no_image 不掉点，是“只读 action 位置的 logits”这个读出方式没用上图像；换成 FieldModel 内的可微 attention 读出后，图像被真正用上，规则符号不需要；no_image 掉到 0.25。仍无慢循环、无标签/奖励外监督、无音频/视频；240 场景的简单任务，不能夸大成相元/L1。

**v0 高置信写回（`field_event_writeback_v0.py`）**：训练 full attention 事件读出（输入仍不含 feedback token，零泄漏）；测试 40 场景，事件 acc 0.95；置信阈值 0.9：**29/40** 写入，写回平均置信 0.973；把预测的 feedback_control token 追加回同一 field，写回后总 tokens 5162（该批次），场保存/重载一致，模型 `state_dict` 往返一致。**限制**：只做高置信写回，没有慢循环/权重固化；没写回的 11 条仍低置信；候选符号不是原子；不主张 L1/相元。

**v0 写回后的再读出（`field_event_writeback_effect_v0.py`，同一 40 测试场）**：把预测的 feedback_control token 追加回场后再跑同一事件读出：
- 准确率 **0.950 → 0.950**；平均置信 **0.9401 → 0.9399**；预测改变数 **0**。
- **负面结果**：写回 token 虽然进了场，但没有改变下一次读出；说明当前 attention 读出没有利用这个追加 token（或追加位置/训练方式不敏感）。没有慢循环/权重固化；不主张写回产生了因果作用。

**v0 前一步 feedback token 是否帮后一步读出（`field_feedback_prev_event_v0.py`）**：3 步随机轨迹，目标是第 3 步事件；输入不含目标 feedback token，只可含前两步 feedback：
- with_prev（421 tokens）：test acc **0.575**；no_prev（419 tokens）：test acc **0.650**；
- 第 3 步事件分布：moved 138、blocked 49、no_block 47、moved+fall 6，其余 0；类别仍不均衡；
- **负面结果**：把前一步 feedback 放进同一场，反而让准确率从 0.65 降到 0.575；它没有提供稳定帮助，可能是干扰/过拟合。无慢循环；无人工标签；不是 L1/相元。

**v0 新种子泛化 + 注意力池 slow（`field_event_generalize_v0.py`）**：用事件读出模型在**新种子**的同一 8 个场景家族上评估，240 场景：
- 新种子事件准确率 **0.9417**（旧测试约 0.95）；不训练；
- 把 240 个 attention 池化向量写入 OnlineState：slow 有效秩 **21.06**，stable rank **1.59**，前五奇异值 0.366 / 0.242 / 0.065 / 0.056 / 0.052；`n=240`，state_dict 键 fast/m2/mean/n/slow。
- 限制：同场景家族、新随机种子，不是 OOD；没有 slow replay/写回训练；没有音频/视频；仍非相元/L1。

**v0 OOD 3–5 块场景（`field_event_ood_v0.py`）**：用 8 个 1–2 块场景家族训练的事件模型，直接测 240 个随机 3–5 块场景（新布局/动作）：
- 240 场景中只有 **138** 个事件属于训练时 7 类；另有 **102** 个未知事件（`blocked+fall` 54、`no_block+fall` 46、`blocked_heavy+fall` 2）；
- 已知事件准确率 **0.667**；说明事件标签空间本身不完整，训练分布外大量事件类型没定义；
- 模型参数 257,096；无新训练、无慢循环；不是 L1/相元。这个 OOD 结果同时暴露了“事件类别集合”需要扩展，不能拿已知类准确率掩盖未知事件。

**v1 组合事件空间（`field_event_ood_v1.py`）**：事件集合扩展为 10 类（moved/blocked/blocked_heavy/pushed/no_block 及各自 +fall），1200 个随机 3–5 块场景（无未知事件）：
- 事件分布严重不均衡：moved+fall 613、blocked+fall 343、no_block+fall 197、blocked_heavy+fall 23、pushed+fall 11、moved 6、no_block 5、blocked 1、pushed 1；blocked_heavy 0；
- 900 训练 / 300 测试，输入不含 feedback token；train loss 1.374 → 0.706；test loss 0.681；**test accuracy 0.687**；
- 模型 257,291 参数；没有慢循环、没有音频/视频；候选符号不是原子；类别不均衡仍明显，0.687 不能当通用规则能力或 L1/相元。

**v1 类加权组合事件（`field_event_balanced_v0.py`）**：同一 1200 随机场景、同一 900/300 划分，用逆频率类权重训练 30 epoch：
- 训练集稀有事件极少：blocked_heavy 0、blocked 1、pushed 1、no_block 4、moved 6、pushed+fall 8；
- test overall **0.683**（约等于未加权 v1 的 0.687），macro **0.359**；
- 逐类召回：no_block+fall 0.963、moved+fall 0.776、blocked+fall 0.417；`no_block` 0、`blocked_heavy+fall` 0、`pushed+fall` 0；多个类测试集无样本；
- 结论：**损失类加权没有救回稀有类**；问题在训练数据里稀有事件几乎不存在（0–8 条），必须靠场景生成/课程补足样本，而不是改 loss 权重。无慢循环/写回；不是 L1/相元。

**v0 均衡场景课程（`field_event_curriculum_v0.py`）**：10 个事件类各用固定场景模式生成 60 个（共 600，expected=actual，mismatch 0）；480 训练 / 120 测试：
- train loss 2.323 → 0.037；test loss 0.037；test overall **1.000**，macro **1.000**，10 类逐类召回全 1.0；模型 257,291 参数。
- **必须限制**：每类只有一个固定布局（同一场景模式复制 60 次），测试是从同一 600 里随机划分的；这属于**记住了模式**，不是泛化。之前随机 3–5 块 OOD 只有 0.687，两者不能混为一谈。没有慢循环、没有音频/视频；候选符号不是原子；不是相元/L1。

**v1 随机布局 + 新种子测试（`field_event_curriculum_v1.py`）**：10 个事件类，每类 48 训练 / 12 测试；水平位置和空中块列随机；训练/测试用不同种子：
- 修正 pushed 的列范围后，`expected != actual`：train **0**、test **0**；
- test loss 0.760；test overall **0.633**，macro **0.633**；
- 逐类召回：blocked+fall 1.0、blocked_heavy+fall 1.0、moved+fall 1.0、no_block 1.0、pushed 1.0、pushed+fall 1.0；no_block+fall 0.333；blocked 0、blocked_heavy 0、moved 0；
- 对比固定布局 v0 的 1.0，随机布局 + 新种子降到 0.633；说明固定布局的 1.0 主要是记住布局，不是规则泛化。没有慢循环、无音频/视频；候选符号不是原子；不是 L1/相元。

**v0 随机布局课程混淆诊断（`field_event_curriculum_v1_confusion.py`）**：同一 480/120 划分重训 30 epoch，10×10 混淆：
- base 类（5 个无 fall）准确率 **0.400**；+fall 类准确率 **0.867**；
- base→fall 误分 **36** 条，fall→base **8** 条；
- `blocked` 12/12 全判成 `blocked+fall`；`blocked_heavy` 12/12 → `blocked_heavy+fall`；`moved` 12/12 → `moved+fall`；`no_block+fall` 8/12 判成 `no_block`；`no_block`、`pushed`、`pushed+fall` 各 12/12 正确；
- 这证实模型学到了“空中块/fall 模式”捷径：三个 base 类完全没召回，+fall 类靠 fall 线索拉高。没有慢循环；不是相元/L1。

**v0 成对对照 blocked vs blocked+fall（`field_event_pair_v0.py`）**：只保留两类（同地面块，+fall 额外有空中块），随机水平/空中位置，训练 240 / 新种子测试 60：
- test accuracy **1.000**；混淆矩阵 [[30,0],[0,30]]；
- 说明：模型在**二分类**下能区分 blocked 和 blocked+fall；之前 10 类混淆里 base→fall 的错分不是图像没信息，而是多类训练/读出竞争或捷径。仍然只是 2 类小测试；无慢循环；不是 L1/相元。

**v0 全部 base/+fall 成对对照（`field_event_pairs_v0.py`）**：5 个 base 各做二分类（base vs base+fall），每对 120+120 训练 / 30+30 新种子测试，随机布局：
- moved / blocked / blocked_heavy / pushed / no_block 五对 test acc 全部 **1.000**，混淆矩阵均为 [[30,0],[0,30]]；
- 说明**每一对单独都能分开**；10 类合并后只有 0.633、且 base→fall 错分严重，问题在**多类/共享读出竞争**，不是二分类能力缺失；
- 仍是 5 个二分类小测试（每对 60 测试）；没有慢循环；不是相元/L1。

**v0 层级读出（`field_event_hier_v0.py`）**：共享 FieldModel + attention，拆成 base 5 类头与 fall/no-fall 2 类头联合训练；同一随机布局 480/120 划分、新种子测试：
- train loss 2.690 → 0.126；test base acc **1.000**、fall acc **1.000**、组合事件 acc **1.000**；模型 257,096 参数；
- 说明之前 10 类单头 0.633 主要是**多类读出竞争**，拆成 base×fall 层级后能恢复；但仍是 10 事件小任务、固定场景家族随机布局；没有慢循环、无音频/视频；候选符号不是原子；不是 L1/相元。

**v0 层级读出的 OOD（`field_event_hier_ood_v0.py`）**：层级 base(5)+fall(2) 模型在均衡课程 480 上训练，直接测 240 个随机 3–5 块场景：
- base acc **0.250**；fall acc **0.892**；组合事件 acc **0.221**；
- OOD 事件分布极端偏 fall：moved+fall 125、blocked+fall 74、no_block+fall 33、blocked_heavy+fall 4、pushed+fall 2、moved 1、blocked 1（238/240 带 fall）；
- 说明层级读出的 1.0 只适用于课程分布；换 3–5 块随机布局后 base 事件基本失效，fall 分支靠“有没有 fall”仍高。没有 feedback token、没有慢循环；不是 L1/相元。这也暴露 OOD 测试类别和课程训练类别不匹配。

**v0 均衡 3–5 块 OOD 测试（`field_event_ood_balanced_v0.py`）**：层级 base/fall 模型（均衡课程 480 训练）测 240 个 3–5 块带地面干扰块的新场景，10 类各 24：
- expected=actual，mismatch **0**；
- base acc **0.854**，fall acc **0.825**，组合事件 acc **0.733**；
- 对比之前随机 3–5 块测试：当时 238/240 带 fall，分布偏斜，base 只有 0.25、组合 0.221；均衡后 0.733，说明**评测分布平衡**很关键；
- 但 0.733 仍不是 1.0；没有慢循环、无音频/视频；候选符号不是原子；不是 L1/相元。

**v0 均衡 OOD 残差混淆（`field_event_ood_balanced_confusion.py`）**：同一均衡 3–5 块 OOD 测试、重训 30 epoch（seed 15）：
- test overall **0.742**；base acc **0.742**；fall acc **1.000**；预测 base/fall 各 120，真值也各 120；
- 混淆矩阵里**没有 base↔fall 跨组错误**：所有错误都在组内（moved→blocked/blocked_heavy/pushed 等；moved+fall 只错到其他 +fall 类）；
- 逐事件召回：blocked 1.0、blocked+fall 1.0、blocked_heavy+fall 0.833、blocked_heavy 0.75、no_block 0.792、no_block+fall 0.792、pushed+fall 0.708、pushed 0.583、moved+fall 0.5、moved 0.458；
- 说明：层级结构确实修掉了 fall 判别，OOD 残差主要是 base 事件之间的混淆；不是完整规则/L1；无慢循环/写回。

**v0 层级读出 + 显式动作 one-hot（`field_event_hier_action_v0.py`）**：同一均衡课程 480 训练 / 均衡 3–5 块 OOD 240 测试，在 attention 池化向量后拼接动作 one-hot 再过 base/fall 头：
- base acc **0.871**，fall acc **1.000**，组合事件 acc **0.871**（动作拼接前是 0.742）；模型 257,131 参数；
- 逐事件召回：blocked 1.0、blocked+fall 1.0、moved+fall 1.0；blocked_heavy+fall 0.917、moved 0.917；blocked_heavy 0.833；no_block 0.792、no_block+fall 0.792；pushed+fall 0.75、pushed 0.708；
- 说明 base 混淆有相当一部分是**动作信息未进读出**，把动作显式给头后 OOD 从 0.742 提到 0.871；但 pushed/no_block 仍有错误，且没有慢循环/写回/音频；不是 L1/相元。

**v0 动作增强层级 OOD 残差混淆（`field_event_hier_action_confusion.py`）**：同均衡课程/均衡 3–5 块 OOD，重训 30 epoch：
- overall/base **0.871**，fall **1.000**；预测 base/fall 各 120（真值也各 120）；
- 无 base↔fall 跨组错误；残差全部在组内：moved 2→blocked；blocked_heavy 4→blocked；pushed 7→blocked；no_block 2→blocked、3→pushed；fall 组 blocked_heavy+fall 2→blocked+fall、pushed+fall 6→blocked+fall、no_block+fall 2→blocked_heavy+fall、3→pushed+fall；
- 说明动作拼接明显救了 base 混淆（moved 0.917、blocked 1.0、fall 1.0），但 pushed→blocked 仍是最主要错误（7/24 基础、6/24 fall）；没有慢循环/写回；不是 L1/相元。

**v0 pushed vs blocked 二分类对照（`field_event_pair_pushed_blocked_v0.py`）**：随机 3–5 块、带地面干扰块的 OOD 风格场景，只分 pushed / blocked：
- 训练 240 / 新种子测试 60；test acc **1.000**；混淆 [[30,0],[0,30]]；
- 说明 pushed→blocked 的 0.708 残差不是图像没信息，而是 5 类 base 头内的多类竞争/读出问题；和之前 base/+fall 二分类 1.0 一致；
- 只是二分类小测试；没有慢循环/写回；不是 L1/相元。

**v0 base 5 类 one-vs-one 投票（`field_base_pairwise_vote_v0.py`）**：随机 3–5 块、带地面干扰块的 OOD 风格场景；5 个 base 事件、10 个二分类对，共享同一 177-token 场布局，每个对用动作 one-hot + attention + 二分类头：
- 训练 300（每类 60）/ 新种子测试 60（每类 12）；
- 10 个对中 8 个 acc **1.0**，`blocked vs blocked_heavy` 与 `blocked_heavy vs pushed` 各 0.958；
- 10 对多数投票的 5 类 OOD 准确率 **1.000**，混淆矩阵为 12×5 对角；
- 说明 base 5 类的残差主要是**单头多类竞争**，One-vs-One 投票可以恢复；但只测了 base（无 fall）、总共 60 测试；没有慢循环/写回/音频；不是 L1/相元。
- 与层级 fall/base 组合时仍需联合验证，不能把 base 的 1.0 和 fall 的 1.0 直接相乘当 10 类 1.0。

**v0 联合 10 类 OOD（`field_event_hier_vote_v0.py`）**：base 5 类用 10 个 one-vs-one 二分类（base-only OOD 训练）+ fall 二分类头（均衡课程训练），测 240 个均衡 3–5 块 OOD 场景：
- pair acc：moved_vs_blocked 0.990、moved_vs_blocked_heavy 1.0、moved_vs_pushed 1.0、moved_vs_no_block 1.0、blocked_vs_blocked_heavy 0.969、blocked_vs_pushed 1.0、blocked_vs_no_block 1.0、blocked_heavy_vs_pushed **0.750**、blocked_heavy_vs_no_block 1.0、pushed_vs_no_block 0.917；
- base acc **0.942**、fall acc **1.000**、组合事件 acc **0.942**（之前层级单 base 头 + 动作是 0.871）；n=240；
- 残差：blocked_heavy 2/24→blocked；no_block 5/24→pushed；blocked_heavy+fall 2/24→blocked+fall、2/24→pushed+fall；no_block+fall 3/24→pushed+fall；
- 仍无慢循环/写回；候选符号不是原子；0.942 是联合小任务结果，不是 L1/相元。

**v0 RGB patch tokenizer（`field_event_rgb_patch_v0.py`）**：改用 4×4×3 RGB patch k-means（k=16，MSE 0.01116；不是灰度均值）编码 120 个 image tokens + 动作/规则，同一层级 action 读出，同一均衡课程 480 / 3–5 块 OOD 240：
- base acc **0.850**、fall acc **0.996**、组合事件 acc **0.850**（灰度 patch 版本是 0.871）；
- 逐事件召回：blocked 1.0、pushed **1.0**（灰度 0.708）、blocked_heavy 0.917、pushed+fall 1.0、blocked_heavy+fall 0.917；但 moved **0.5**（灰度 0.917）、moved+fall 0.5、no_block 0.792；
- 说明颜色对 heavy/light 判别（pushed vs blocked）有帮助，但也改变了表征、moved 变差；总 OOD 没超过灰度。无慢循环；不是 L1/相元。

**v0 灰度+RGB 融合 patch（`field_event_fusion_patch_v0.py`）**：64 维 patch（16 灰度 + 48 RGB），k-means k=16（MSE 0.01027），同一层级 action 读出、同一 480/240 划分：
- base acc **0.779**、fall acc **0.679**、组合事件 acc **0.579**（灰度 .871 / RGB .850）；
- 逐事件召回：blocked 0、pushed 0、blocked_heavy 0.375、no_block 0.792、blocked+fall 1.0、blocked_heavy+fall 0.917、pushed+fall 0.75；
- 融合没有变好，反而比单独灰度/RGB 都差；可能是 64 维 patch 里 RGB 权重压过灰度、k=16 码本不足，或 sample 分布被稀释；没有慢循环、无音频/视频；不是 L1/相元。

**v0 双分支灰度/RGB token（`field_event_dual_token_v0.py`）**：不拼 64 维向量，而是同一场里分别放 120 个灰度 patch token（k=16，MSE 0.00959）和 120 个 RGB patch token（k=16，MSE 0.01116），共 297 tokens；同一层级 action 读出、480/240 划分：
- base acc **0.771**、fall acc **1.000**、组合事件 acc **0.771**（灰度 .871 / RGB .850 / 32维融合 .579）；
- 逐事件召回：moved 0.542、blocked 1.0、blocked_heavy 0.917、pushed 0.583、no_block 0.792、moved+fall 0.542、blocked+fall 1.0、blocked_heavy+fall 0.792、pushed+fall 0.75、no_block+fall 0.792；
- 双分支仍没超过单灰度；只是机制对比，无慢循环、无音频/视频；不是 L1/相元。

**v0 层级特征→在线慢状态（`field_hier_slow_v0.py`）**：均衡课程 480 训练层级 action 模型，平衡 3–5 块 OOD 240 测试；取 480 训练场的 attention 池化向量写入 OnlineState（因果 mean/m2/n + fast/slow），再 replay + 长剪：
- OOD base acc **0.854**、fall acc **0.954**、组合事件 acc **0.813**（同权重随机种子 23 重训，较之前 0.871 略低）；
- slow 有效秩 **7.96** / stable rank **1.027**；前五奇异值 0.803 / 0.0777 / 0.0605 / 0.0503 / 0.0287；长剪清 1628 项，稀疏度 0.397；
- state_dict 键 fast/m2/mean/n/slow，保存/重载完全一致；没有慢训练/权重固化；不是 L1/相元。

**v0 层级向量去均值慢状态（`field_hier_slow_centered_v0.py`）**：同一层级 action 模型（seed 24 重训，OOD 组合 acc 0.779），比较 raw 与 batch 均值中心化后再写入 OnlineReplayState + replay + 长剪：
- raw：slow 有效秩 **4.56**，stable rank **1.013**；前五奇异值 0.887 / 0.0751 / 0.0429 / 0.0266 / 0.0191；剪 755 项；稀疏度 0.184；
- centered：slow 有效秩 **4.07**，stable rank **1.014**；前五 0.907 / 0.0854 / 0.0365 / 0.0267 / 0.0232；剪 774 项；稀疏度 0.189；
- 去均值没有提升，stable rank 仍约 1.01；没有慢训练；不是 L1/相元。

**v0 多头注意力池化（`field_event_multipool_v0.py`，K=4）**：同一层级 action 读出改为 4 个 attention 头，每场产生 4 个池化向量；把 480 训练场的 4 个头向量全部写入 OnlineReplayState + replay + 长剪，OOD 240 评测：
- base acc **0.871**、fall acc **1.000**、组合事件 acc **0.871**（参数 258,670）；
- slow 有效秩 **13.46**、stable rank **1.272**；前五奇异值 0.560 / 0.256 / 0.103 / 0.0402 / 0.0352；长剪清 2102 项，稀疏度 0.513；
- 多头池化把 slow 有效秩从单头约 4.6–8.0 提到 13.46，stable rank 也只有约 1.27，仍偏单一方向；没有慢训练/权重固化；不是 L1/相元。

**v0 多头池化 + head diversity 约束（`field_event_multipool_div_v0.py`，K=4，λ=0.2）**：在多头 attention 池化上加 off-diagonal cosine 惩罚；同一均衡课程 480 / OOD 240，训练后把 4 个头向量写入 OnlineReplayState + replay + 长剪：
- OOD base acc **0.867**、fall acc **1.000**、组合事件 acc **0.867**（无 diversity 的 K=4 是 0.871）；
- 4 个头两两 cosine 均值 **0.192**（头被分开）；slow 有效秩 **18.66**、stable rank **1.703**（无 diversity 时 1.272）；前五奇异值 0.414 / 0.270 / 0.183 / 0.062 / 0.035；剪 1766 项；稀疏度 0.431；
- 说明 diversity loss 确实让头不再塌成一个方向，slow stable rank 从 1.27 提到 1.70；但仍偏低、有效秩有稀疏伪影，没有慢训练；不是 L1/相元。

**v0 多头向量逐场正交后的 slow（`field_multipool_ortho_v0.py`，K=4）**：多头向量先按场 Gram-Schmidt 正交，再写入 OnlineReplayState + replay + 长剪；同一均衡课程 480 / OOD 240：
- OOD base acc **0.833**、fall acc **1.000**、组合事件 acc **0.833**（无正交的 diversity 版本 0.867）；
- 正交前 head pairwise cosine 均值 0.213；slow 有效秩 **19.08**、stable rank **1.808**（之前 diversity 无正交时 1.703）；前五奇异值 0.391 / 0.283 / 0.164 / 0.0772 / 0.0318；剪 2262 项；稀疏度 0.552；
- 逐场正交让 slow stable rank 略有提升（1.70→1.81），但事件准确率反而下降；没有慢训练；不是 L1/相元。

**v0 层级向量白化慢状态（`field_hier_slow_whiten_v0.py`）**：同一层级 action 模型（seed 28 重训，OOD 组合 acc 0.833），比较 raw / centered / PCA-whitened 后写入 OnlineReplayState + replay + 长剪：
- raw：slow 有效秩 **7.76**、stable rank **1.027**；剪 1658 项，稀疏度 0.405；
- centered：slow 有效秩 **4.17**、stable rank **1.014**；剪 1255 项，稀疏度 0.306；
- whitened（整批 480 的协方差，transductive）：slow 有效秩 **23.50**、stable rank **2.697**；前五奇异值 0.239 / 0.217 / 0.139 / 0.102 / 0.0949；剪 2961 项，稀疏度 0.723；
- 白化明显提升 slow 多方向性（stable 1.03→2.70），但用了整批未来统计、不是在线因果；没有慢训练/权重固化；不是 L1/相元。

**v0 在线 EMA 协方差白化（`field_hier_slow_ema_v0.py`）**：只用过去观测的 EMA mean/cov（alpha=0.05，eps=0.01）白化当前层级向量，再写入 OnlineReplayState；对比累计白化状态（同 480 训练场 / OOD 240，seed 29，OOD 组合 acc 0.767）：
- EMA：slow 有效秩 **15.52**、stable rank **1.585**；前五奇异值 0.462 / 0.320 / 0.107 / 0.0405 / 0.0354；剪 1701 项；稀疏度 0.415；
- cumulative：slow 有效秩 **8.54**、stable rank **1.034**；前五 0.795 / 0.0874 / 0.0726 / 0.0575 / 0.0253；剪 1732 项；稀疏度 0.423；
- EMA 状态键含 `cov, ema_n, fast, m2, mean, n, slow`；没有使用未来观测；事件 acc 0.767，仍是小任务；没有慢训练；不是 L1/相元。

**v0 EMA alpha 扫描（`field_hier_slow_ema_sweep_v0.py`）**：同一层级 action 模型（seed 30，OOD 组合 acc 0.804），alpha ∈ {0.01,0.02,0.05,0.1,0.2}：
- 0.01：slow 有效秩 11.76 / stable 1.115；剪 1895；稀疏度 0.463；
- 0.02：15.44 / 1.261；剪 2209；稀疏度 0.539；
- 0.05：**17.01 / 2.070**；前五奇异值 0.359 / 0.337 / 0.0917 / 0.0808 / 0.0388；剪 2502；稀疏度 0.611；
- 0.1：15.97 / 2.015；剪 2549；稀疏度 0.622；
- 0.2：16.57 / 1.781；剪 2466；稀疏度 0.602；
- alpha=0.05/0.1 较稳，但 OOD 事件 acc 0.804 是小任务结果；没有慢训练/权重固化；不是 L1/相元。

**v0 固定 EMA alpha=0.05 稳定性（`field_hier_slow_ema_stable_v0.py`）**：同一 480/240 划分、seed 31 重训层级 action 模型（OOD 组合 acc 0.721），重复构造 EMA 状态两次并保存/重载：
- slow 有效秩 **14.08**、stable rank **1.973**；前五奇异值 0.401 / 0.362 / 0.120 / 0.0476 / 0.0408；剪 2484 项；稀疏度 0.606；
- 两次构造的 slow 秩与范数完全一致；`state_dict` 键 `cov, ema_n, fast, m2, mean, n, slow`，保存/重载完全一致；
- 重复性通过，但 OOD 事件 acc 仅 0.721，stable rank 仍不足 2；无慢训练；不是 L1/相元。

**v0 多种子统计（`field_hier_seed_stats_v0.py`，seeds 31/32/33）**：同一 480/240 划分，层级 action 读出 + EMA alpha=0.05 slow state；每个 seed 重训 30 epoch：
- seed 31：base 0.721、fall 1.000、event 0.721；slow 有效秩 14.08 / stable 1.973；
- seed 32：base 0.775、fall 0.588、event 0.492；slow 有效秩 11.79 / stable 1.069；
- seed 33：base 0.829、fall 0.579、event 0.513；slow 有效秩 16.14 / stable 1.286；
- 均值 event **0.575 ± 0.103**；mean slow 有效秩 14.00 / stable 1.443；没有慢训练；不是 L1/相元。

**v0 独立 fall 头稳定性（`field_fall_head_stability_v0.py`，seeds 31/32/33）**：把 fall 二分类头从层级共享模型里拆出，单独用同一 177-token 场 + 动作 one-hot + 单 attention 头训练（均衡课程 480 / 均衡 OOD 240）：
- 三个 seed 的 fall acc 均 **1.000**；每个 seed TP 120 / TN 120 / FP 0 / FN 0；均值 1.000，std 0；
- 说明共享层级模型里的 fall 波动（0.58–1.0）来自与 base 头的共享/竞争；独立 fall 头在 OOD 上稳定；
- 但这只是 fall 二分类（不含 base），无慢循环、无音频/视频；不是 L1/相元。

**v0 联合 base-OO 投票 + 独立 fall 头多种子（`field_joint_fall_seed_v0.py`，seeds 31/32/33）**：base 5 类用 10 个 one-vs-one 模型在 base-only OOD 上训练一次；fall 头单独在均衡课程 480 上分种子训练；测 240 个均衡 3–5 块 OOD：
- 三个 seed：fall acc 均 **1.000**；joint event acc 均 **0.950**；base accuracy_240 **0.950**；mean joint **0.950**，std ≈ 0；
- 说明共享层级模型里的 fall 波动来自与 base 头共享/竞争；拆开后 fall 稳定，联合 10 类达到 0.950；
- 但仍是 240 条小 OOD 任务；无慢循环/写回、无音频/视频；候选符号不是原子；不是 L1/相元。

**v0 base 5 类 OO 多种子（`field_base_seed_stats_v0.py`，seeds 31/32/33）**：base 10 个 one-vs-one 对独立训练，测 240 个均衡 3–5 块 OOD：
- seed 31 base acc **0.950**；seed 32 **0.954**；seed 33 **0.933**；均值 **0.946 ± 0.009**；
- 未加 fall 头；无慢循环；无音频/视频；候选符号不是原子；不是 L1/相元。

**v0 共享编码器多任务头（`field_event_shared_multihead_v0.py`，失败）**：同一个 FieldModel + attention 同时挂 10 个 base one-vs-one 头 + 1 个 fall 头，base-only OOD 300 + 均衡课程 480 训练，测 240 均衡 OOD：
- base acc **0.054**、fall acc **0.583**、joint event acc **0.054**；10 个 pair acc 仅 0.11–0.65（多数≈0.5）；
- 说明把 11 个任务塞进同一个共享 FieldModel/attention 会互相干扰；之前 .95 的联合结果依赖**独立 pair 模型 + 独立 fall 头**，不是“一个共享场模型多任务”；
- 无慢循环；不是 L1/相元。

**v0 共享 FieldModel + 每任务独立 attention（`field_event_shared_field_headattn_v0.py`，仍失败）**：保留一个共享 FieldModel，但 10 个 pair 头和 fall 头各用独立 attention 层；同 base 300 + 课程 480 / OOD 240：
- base acc **0.525**、fall acc **0.796**、joint **0.408**；pair acc 从 0.229 到 1.0 不等；
- 把 attention 也拆开后仍远低于独立模型（0.95），说明问题不只在共享 attention，**共享 FieldModel 本身也会让 11 个任务互相干扰**；
- 无慢循环；不是 L1/相元。

**v0 分段共享 FieldModel（`field_event_shared_staged_v0.py`，失败）**：先只用 base 5 类头训练共享 FieldModel/attention 20 epoch；冻结 FieldModel/attention/base 头后，只训 fall 头 20 epoch；测 240 均衡 OOD：
- base acc **0.417**、fall acc **0.558**、joint **0.258**；
- 说明即便分段训练 + 冻结，共享 FieldModel 仍无法同时保住 base 与 fall；目前联合 .95 只能来自独立模型/独立头；
- 无慢循环；不是 L1/相元。

**v0 共享场 + 任务适配器（`field_event_shared_adapter_v0.py`，3 seeds）**：共享 FieldModel/attention，base 5 类头和 fall 2 类头各接一个 D→D ReLU 适配器；均衡课程 480 / OOD 240：
- seed 31：base .825、fall .938、event .796；seed 32：base .854、fall .604、event .513；seed 33：base .763、fall .983、event .763；
- 均值 base **0.814**、fall **0.842**、event **0.690**；模型 265,451 参数；
- 比 11 个共享头崩溃好，但远低于独立模型/独立头（.95），且 fall 仍随 seed 波动（.604–.983）；适配器没有解决共享场的任务干扰；无慢循环；不是 L1/相元。

**v0 共享 FieldModel + 两个任务专属 attention（`field_event_twohead_taskattn_v0.py`，3 seeds）**：只保留 base 5 类头 + fall 2 类头两个任务，共享 FieldModel，但每个任务有独立 attention；均衡课程 480 / OOD 240：
- seed 31：base .863、fall 1.000、event .863；seed 32：base .838、fall 1.000、event .838；seed 33：base .863、fall 1.000、event .863；
- 均值 base **0.854**、fall **1.000**、event **0.854**；模型 257,196 参数；
- 与 11 个共享头崩溃（base .054）相比，两任务共享场可跑；说明崩溃来自**多任务头数量/任务竞争**，不完全是共享 FieldModel 本身；但 base 仍低于独立模型/独立头（.95）；无慢循环；不是 L1/相元。

**v0 双头共享场 → 慢状态（`field_twohead_slow_v0.py`）**：共享 FieldModel + base/fall 两任务 attention；每场取 base/fall 两个池化向量写入 OnlineReplayState + replay + 长剪；seed 32，均衡课程 480 / OOD 240：
- base acc **0.838**、fall acc **1.000**、event acc **0.838**；
- slow 有效秩 **12.17**、stable rank **1.550**；前五奇异值 0.505 / 0.357 / 0.0619 / 0.0361 / 0.0358；剪 1543 项；稀疏度 0.377；`state_dict` 往返一致；
- 说明两任务共享场可产出两类注意力向量并写入慢状态，但 slow stable rank 仍只有 1.55；无慢训练；不是 L1/相元。

**v0 双头共享场写回效果（`field_twohead_writeback_v0.py`）**：在双头共享场上，高置信（阈值 0.9）预测事件 token 写回场；未达阈值写 pad 保持等长；240 个 OOD 场中写回 215 条：
- 写回前 base .863 / fall 1.000 / event .863；写回后 **完全相同**（base .863 / fall 1.000 / event .863）；
- 说明写回事件 token 即使进了场，当前的 attention/字段读出也没有使用它；与之前单事件模型写回无变化的负结果一致；
- 无慢循环；不是 L1/相元。

**v0 写回 token 的 attention 诊断（`field_twohead_writeback_attn_v0.py`，seed 34）**：双头共享场写回后，检查最后一个 token 的 attention 权重：
- 写回前最后 token（candidate_symbol）：base 头权重 **0.00535**、fall 头 **0.000135**；
- 写回后最后 token（feedback token）：base 头 **0.00284**、fall 头 **0.000220**；
- 写回前后 event 准确率均为 **0.771**；预测改变 **0**；
- 反馈 token 权重还低于序列平均（1/178≈0.00562），说明 attention 基本没看写回 token；这是“写回无效”的直接解释；无慢循环；不是 L1/相元。

**v0 高置信输出写回 slow 状态（`field_twohead_writeback_slow_v0.py`，seed 35）**：双头共享场读出后，把置信度 ≥0.9 的 202/240 个测试场 attention 池化向量写入 OnlineReplayState（不是追加 field token）+ replay + 长剪：
- base acc **0.875**、fall acc **1.000**、event acc **0.875**；
- slow 范数 0 → **0.400**（写入确实改变状态）；slow 有效秩 **17.77**、stable rank **1.252**；前五奇异值 0.469 / 0.173 / 0.0969 / 0.0673 / 0.0427；剪 2161 项；稀疏度 0.528；
- `state_dict` 键 fast/m2/mean/n/slow，保存/重载一致；
- 这是把高置信结果写进慢状态的机制验证；**没有**验证写回后 OOD 读出是否改善；无慢训练；不是 L1/相元。

**v0 slow 检索度量（`field_twohead_slow_retrieval_v0.py`，seed 36）**：双头共享场 z 写入 train OnlineReplayState；测 OOD 240 的 kNN 检索，比较 raw cosine 与 `q @ slow @ k` 慢双线性：
- raw cosine kNN：event **0.821**（base .821、fall 1.000）；
- slow 双线性 kNN：event **0.200**（base .304、fall .892）——明显更差；
- slow 有效秩 7.76 / stable rank 1.027；前五奇异值 0.797 / 0.0760 / 0.0659 / 0.0475 / 0.0268；剪 1666 项；稀疏度 0.407；
- 说明当前 slow 矩阵（stable rank≈1）不能当检索度量；raw 特征检索反而可用；无慢训练；不是 L1/相元。

**v0 慢状态 ΔW（`field_slow_delta_retrieval_v0.py`，seed 37）**：从 train Hebbian slow0 出发，训练低秩 ΔW=U V^T（rank 16，监督对比 replay，train 480）；S=slow0+ΔW；OOD 240 kNN：
- raw cosine event **0.658**；slow0 **0.200**；slow ΔW **0.613**；
- slow0 有效秩 8.21 / stable 1.041；ΔW 后有效秩 7.34 / stable **1.809**；前五奇异值 2.111 / 1.431 / 1.000 / 0.675 / 0.271；
- `state_dict` 往返一致；ΔW 把 slow 检索从 0.200 拉回 0.613，但仍低于 raw 0.658；说明低秩 ΔW 能修正 slow 的多方向性，但还没超过原始特征；无 L1/相元。

**v0 慢状态 ΔW 加秩（`field_slow_delta_retrieval_r64_v0.py`，rank 64，seed 37）**：同 seed 37，把 ΔW 低秩从 16 加到 64（U/V 为 64×64）：
- raw cosine **0.658**、slow0 **0.200**、slow+ΔW **0.767**；
- ΔW 后有效秩 7.11 / stable rank **1.977**；前五奇异值 4.559 / 2.858 / 2.576 / 2.108 / 0.994；
- 说明慢状态 ΔW 可以补到超过 raw 特征（0.767 > 0.658）；但 ΔW 是低秩监督对比训练，不是完整慢循环；未测长剪后复测；仍是 240 条 toy 检索；不是 L1/相元。

**v0 慢状态 ΔW rank64 多种子（`field_slow_delta_retrieval_r64_v0.py`，seeds 37/38/39）**：
- raw cosine event：0.658 / 0.767 / 0.696，均值 **0.707**；
- Hebbian slow0：0.200 / 0.167 / 0.196，均值 **0.188**；
- slow0 + ΔW rank64：0.767 / 0.792 / 0.808，均值 **0.789**；
- ΔW 在三个 seed 都超过 raw；slow stable rank 1.665–2.235；三次 `state_dict` 往返均一致；ΔW 为低秩监督对比训练，不是完整慢循环；未测长剪后复测；不是 L1/相元。

**v0 slow ΔW 长剪（`field_slow_delta_prune_v0.py`，seeds 37/38/39）**：对 rank64 ΔW 后 slow 矩阵按绝对值阈值做幅度长剪，再测 OOD 240 kNN：
- 三个 seed 均值：稀疏度 0% **0.789**；25% **0.788**；50% **0.768**；75% **0.704**；90% **0.525**；95% **0.456**；
- seed 37/38/39 在 50% 稀疏度分别为 0.767 / 0.746 / 0.792；75% 为 0.683 / 0.696 / 0.733；
- 50% 长剪均值基本无损失；75% 仍接近 raw 均值（0.707），90% 起明显掉；
- 三次 `state_dict` 往返一致；这是幅度剪枝，不是完整慢循环；不是 L1/相元。

**相关 toy：L1 token-field read/write toy v6（`l1_field_readwrite_v6.py`，3 seeds 20263001–3，passed=true）**：v5 只在 N=4 训练，N=6 掉到 .55；v6 改为训练 batch 的 N 从 {2,4,6} 随机取（同一 batch 等长），同 v10 冻结 encoder、同 `L1FieldReadModel`、同 40/42 池、1200 步：
- read N=2/4/6 全 **1.0**；write N=2/4/6 全 **1.0**；N=6 均值 read/write **0.995**；
- 3 seeds read/write：1.0/1.0；fast/slow 范数约 .33–.38/.043–.047；no NaN；writeback field 重载 exact；state_dict reload exact；
- 探索性外推（`l1_field_readwrite_v6_long_eval.py`，N=8/10 未预注册）：N=8 read/write 均值约 **.625/.628**（三 seed .590–.655）；N=10 均值约 **.513/.510**（三 seed .460–.545）——{2,4,6} 训练的长度泛化边界在 6 左右，N=8/10 掉下来；
- 说明 N=6 长度泛化可以通过变长训练修好；但仍是 toy field read/write（40/42 池，keys/values 为数学符号/算符/图形/语言原子），不是 L1 学习，不是统一场主干，不是 L1/相元。

**相关 toy：L1 token-field read/write toy v8（`l1_field_readwrite_v8.py`，3 seeds 20263001–3，passed=true）**：把训练 batch 的 N 从 {2,4,6} 扩大到 {2,4,6,8,10}，同 v10 冻结/同模型/同池/1200 步：
- N=2/4 read/write 全 **1.0**；N=6 均值 **0.930**；N=8 均值 read/write **0.860 / 0.857**；N=10 均值 **0.728 / 0.732**；
- 探索性 N=12 外推均值 read/write **0.503 / 0.500**（未预注册）；
- `passed=true`；writeback field 重载 exact；state_dict reload exact；
- **v7 消融保留**：关闭 fast/slow 更新与使用后，v6 的 N=2/4/6 仍 1.0/1.0/1.0；说明在这 40/42 池 toy read/write 上，动态突触当前没有可见收益；
- 仍是 toy field read/write；不是 L1 学习，不是统一场主干，不是 L1/相元。

**v8 长度 fast/slow 消融 v9（`l1_field_readwrite_v9.py`，3 seeds，passed=true）**：同 v8 训练 N={2,4,6,8,10}，但关闭 fast/slow 更新与使用（fast/slow 保持 0）：
- N=2/4/6 read/write 全 **1.0**；N=8 均值 **0.957 / 0.957**；N=10 **0.832 / 0.840**；探索性 N=12 均值约 **0.572 / 0.575**；
- 与 v8（带 fast/slow）比：N=8 .860/.857、N=10 .728/.732、N=12 .503/.500 —— **关闭 fast/slow 反而更高**；
- 说明在这套 40/42 池 toy field read/write 上，当前 fast/slow 动态突触没有可见收益，甚至略损；仍是 toy，不是 L1/统一场主干/相元。

**v10 可训 slow ΔW（`l1_field_readwrite_v10.py`，3 seeds，passed=true）**：同 v9（fast/slow 保持 0、N={2,4,6,8,10} 训练），加一个可训全秩 `mem_delta`（48×48，零初始化）到 hidden：
- N=2/4 read/write 全 **1.0**；N=6 均值 **0.985 / 0.987**；N=8 **0.872 / 0.870**；N=10 **0.737 / 0.735**；探索性 N=12 约 **0.507 / 0.517**；
- 对比 v8（Hebbian fast/slow）：N=8 .860/.857、N=10 .728/.732，v10 略高但仍远低于 **v9（fast/slow 关闭）N=8 .957 / N=10 .832**；
- 模型 373,248 参数；`passed=true`；state reload exact；结论：可训 slow ΔW 允许有梯度贡献（略优于 Hebbian），但在这套 toy 上仍不如彻底关闭慢状态；不是 L1/相元。

**相关 toy：L1 token-field read/write toy v11（`l1_field_readwrite_v11.py`，3 seeds，passed=true）**：把训练 N 继续扩到 {2,4,6,8,10,12}，fast/slow 关闭：
- N=2/4 read/write 全 **1.0**；N=6 均值 **0.995**；N=8 **0.982 / 0.978**；N=10 **0.925**；N=12 **0.735 / 0.750**；探索性 N=14 均值约 **0.593**；
- 3 seeds、1200 步、同 40/42 池；writeback field re-load exact；state reload exact；
- 仍是 toy field read/write，不是 L1 学习、不是统一场主干、不是相元。

**相关 toy：L1 token-field read/write toy v12（`l1_field_readwrite_v12.py`，235 原子池（未含后来 ext3；当前表 245），3 seeds，passed=true）**：把 key/value 池从 40/42 子集改为 `load_atoms()` 的全部 235 个原子 token，同 v11（N={2,4,6,8,10,12}、fast/slow 关闭、1200 步）：
- N=2/4 read/write 约 1.0；N=6 均值 **0.987 / 0.983**；N=8 **0.913 / 0.918**；N=10 **0.787 / 0.782**；N=12 **0.635 / 0.633**；探索性 N=14 约 **0.498 / 0.502**；
- `key_pool_size=235`、`value_pool_size=235`；均值 read/write 0.9967；`passed=true`；writeback field/state reload exact；
- 说明在 235 原子池（未含后来 ext3；当前表 245）上 read/write 仍过线（N≤10）；但池内包含规则候选/多模态候选，且仍是 toy，不是 L1/统一场主干/相元；N=12 起变差，长度和池大小都压着。

**跨模态 token readout toy（不是场里学相元；`crossmodal_field_add_v0.py`，3 seeds）**：一个 flat field 里放**图像 patch token（image 模态，4 个）+ 一个数学 digit token（math 模态，0–9）**，目标 `(digit + math) % 10`；模型是共享 FieldModel + attention readout，训练静态权重；没有按模态分开的 encoder：
- full acc 三个 seed：.855 / .869 / .862，均值 **0.862**；
- no_image（图像 token 换成 pad）：.077 / .084 / .111，均值 **0.091**；
- no_math（数学 token 换成 pad）：.064 / .084 / .094，均值 **0.081**；
- wrong_image（换错图像）：.111 / .111 / .064，均值 **0.095**；
- 参数量 257,291；chance≈.10；同一词表/同一场/同一 attention；图像和数学必须同时在同一个场里，输出才对。
- **这只是 token readout：证明 token 化后同场能学映射；不是“场里从感知+接触+反馈学出相元”，也不是 L1/相元**；没有慢循环；不当作 v5 主线进展。

**raw-field contact v0（`raw_field_contact_v0.py`，3 seeds；不是相元）**：按用户纠偏，不走 token 词表/候选规则符号，直接用 RealRuleField 的原始 RGB `[48,40,3]` + 动作（5 类）进一个连续场（Conv patch encoder → 连续 patch tokens + action token → attention → 10 世界事件反馈）；训练 480、测试 240 均衡 OOD：
- full event acc：.400 / .400 / .346，均值 **0.382**；no_image 均值 .200；no_action 均值 .144；
- 参数 8,299；没有 k-means token、没有规则符号表、没有手写规则；目标只来自世界反馈事件；
- **结果很低**，仍只是 raw-field event readout/分类，没有慢循环、没有学出不可再分规则，**不是相元**；但这是把原始感知+动作+反馈放进场的第一个直接尝试，负结果保留。

**raw-field contact v1（`raw_field_contact_v1.py`，1200 场景/60 epoch；不是相元）**：同 v0 结构（原始 RGB+动作→10 世界事件；无词表/规则符号/手写规则），只增加训练场景 48→120/类（1200 条）和 30→60 epoch：
- full event acc：.400 / .804 / .363，均值 **0.522**；三个 seed 方差很大；
- no_image 均值 .200；no_action 均值 .228；参数仍 8,299；
- 仍只是 raw-field event 分类，**不是场里学出不可再分规则**；没有慢循环；不是 L1/相元；seed 32 的 .804 是孤立点，不能当稳定能力。

**raw-field contact v2（`raw_field_contact_v2.py`，3 conv + 位置 + 动作 token，3 seeds；不是相元）**：同 v1 数据/目标，扩大感受野到 63,499 参数：
- full event acc：.850 / .962 / .892，均值 **0.901**；
- no_image（零图）：.100 / .200 / .100，均值 **0.133**；
- no_action（零动作）：.850 / .871 / .892，均值 **0.871**；
- **动作几乎无贡献**：full .901 vs no_action .871，说明模型主要靠图像分类，没学到接触/动作规则；这不是相元，也不是场里学出的因果规则。

**music octave rule field v0（`music_octave_field_v0.py`，3 seeds；不是相元）**：音乐域第一条原生规则测试——**不喂 token 词表**，直接用原始正弦波形（0.2s，8kHz；训练 f1∈[110,440]Hz）比较一对音；标签 1 当 f2/f1∈{0.5,1,2}（八度等价），0 为非八度比；共享 Conv1d 音频场编码每个音，再比较一对编码：
- 测试 f1∈[55,880]Hz（部分频率 held-out）：full 三 seed .790/.668/.673，均值 **0.710**；
- zero_audio（零波形）均值 **0.510**；shuffled second tone（打乱第二音）均值 **0.491**；chance≈.5；
- 31,682 参数；3 seeds、60 epoch；没有慢循环、没有写回；
- 只说明“一条原生音乐规则（八度等价）在原始波形场里可学到高于 chance 的部分信号”；**不是乐理规则全学会，不是相元**；仍远未到统一场/完整音乐规则场。

**music octave rule field v1（`music_octave_field_v1.py`，1600 train/80 epoch；3 seeds；不是相元）**：在 v0 上增加 1600 训练对/80 epoch，并加入 `|ea-eb|`、`ea*eb` 比较特征；输入仍是原始正弦波形，不喂 token 词表：
- 测试 55–880Hz（训练 110–440）：full .845 / .868 / .860，均值 **0.858**（v0 为 .710）；
- zero_audio 均值 .530；shuffled_second_tone 均值 .473；chance≈.5；
- 64,578 参数；仍只覆盖“八度等价”一条规则；**不是音乐规则全学、不是相元**；无慢循环、无写回。

### 4.3 反面证据（必须保留）
在改为真实规律场之前，颜色/位置 5×5 游戏沙盒上：
- shared、color_only、position_only 三个 REINFORCE 策略全部退化（动作塌成单一动作或立刻 pick）；
- 固定 eval seeds 下 random 位置 11/20，而训练策略只有 1–2/20；
- 结论：**任意游戏规则 + 奖励**不能长出规律相元；不是算法不够，是场不对。

## 5. 不主张 / 限制

- 不主张 L1 完成、不主张 AGI、不主张“世界唯一”。
- 现在的“感知”是手写的；规则归纳是符号的；**没有**把候选规则接入神经统一场，**没有**训练快/慢循环，**没有**写回 `state_dict`。
- 候选规律没有通过完整“不可再分/组合/跨域迁移”检验，**不叫相元**。
- 支撑移除规则依赖程序化课程模板，不是自主探索发现的；自动课程已覆盖同重量堆叠，但仍是模板出题。
- 颜色/位置负结果保留在旧文件；不覆盖、不删。

## 6. 复现文件

- `real_rule_field_v0.py`、`real_rule_field_v0_smoke.json`
- `real_rule_summary_v0.py`、`real_rule_summary_v0_results.json`
- `real_rule_field_plan.md`
- 负结果：`sandbox_rl_ablation_results.json`、`sandbox_rl_ablation_v2_results.json`

## 7. 下一步

1. 有针对地接触/探索，补“推走支撑→上块下落”的组合规则，并做组合干预；
2. 把总结器从符号统计接到统一场的慢循环（回放、候选规则、写回）；
3. 定义相元候选的最小充分条件，补跨场景 held-out；失败继续保留。

## 8. 未解矛盾：静态相元与后天总结的相元无处存放（2026-12-24 用户指出）

这是架构级瓶颈，不是普通工程问题；**本稿不假装已解决**。

- **定义口径**：相元是出厂权重里的基本规则；NSML 本子装阅历/作品，**相元不进 NSML**。
- **训练事实**：当前学到的相元/规律冻结在静态权重里，推理期不更新。
- **矛盾**：慢循环/回放会从新经验中总结出候选相元；候选相元**写不进冻结权重**，按定义正式相元也**不能存进 NSML**。于是**正式相元没有合法的存放处**，只能作为经验/作品/候选记录留在 NSML 或外部账本，不能成为“相元”。
- **候选存放补充（用户 2026-12-24 提问）**：新学会的**候选相元**可以临时以**非 token 形式**（连续向量 / 规则增量 / 低秩规则图）存入小家伙 NSML 的候选相元页，并带 provenance、confidence、version、验证状态；它不是正式相元，不能自动晋升进冻结权重。候选页是慢循环的暂存/验证入口，不解决正式相元的固化矛盾。
- **与 v5 的冲突**：慢循环固化/ΔW 需要可写的慢状态；一旦可写慢权重被当作相元，就打破“相元出厂冻结”；若不算相元，后天总结又无法进入相元层。当前 toy（L1 field read/write、slow ΔW、writeback）都没有解决这个定义缺口。
- **不能写成的结论**：不宣称学会了相元、不宣称 L1/AGI；最小闭环第②条仍不成立。
- **待用户拍板**：后天相元是否允许存在？存在哪里（可写慢权重/NSML 的候选相元层/其他）？未定之前不提出假方案。

## 9. 训练侧规则场的现实约束：全模态模型 + 分课程项目规则场并行训练（2026-12-24 用户拍板）

用户原话：“小家伙是全模态的，但是我们目前没有能力给他一个全模态规则场，我们只能每种模态划分课程项目，按课程项目建规则场，并行训练，就这么办。”

- **模型侧**：小家伙仍是全模态模型；一个统一 token 场/NSML 模态、一个共享主干；不按模态另建独立模型/库/页表。
- **训练侧**：目前没有能力建覆盖全部模态的单一全模态规则场，因此按模态划分课程项目（语言文字、数学/逻辑、图片/图形、音乐、视频、编程等），每个课程项目各自建规则场，再并行训练。
- **并行对象**：同一模型上的多个课程项目规则场/数据流，不是多个小家伙；共享权重和 NSML 模态。
- **验收**：每项目分别设原生单位、规则、留出集、干预验收；未通过不能冒充学会；梯度冲突/遗忘用 loss 配比/回放等处理，具体未验证。
- **边界**：不解除第 8 节静态/后天相元矛盾；不把全模态规则场假装已建成。
- **与相元定义的关系**：不改变第 2 节相元定义（不可再分割的基本定理/法则/规律/规则；在出厂静态权重；不进 NSML 本子）；**出厂前训练仍必须学相元**。按模态拆课程项目规则场只是训练组织方式，因为目前没有能力构造覆盖全部模态的单一全模态规则场；不是把课程条目/整篇知识/案例当相元。每个项目仍要拆到不可再分相元；跨模态共有规则/统一规则场仍未建成；限制在规则场构建侧，不是模型只做单模态。
- **与相元可得性的关系**：每个课程项目规则场必须提供第 2.3 节的交互截面——可观测、可接触、可反馈、可反事实重放，并把最小规则核写进权重；只有 feed/标签/文字描述不算相元训练。
