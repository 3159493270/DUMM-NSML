# 统一场 v5 · 当前状态（2026-12-24 重写）

> 历史 STATUS 已移到 `STATUS-history-toy.md`；旧结果保留，但不再当主线依据。
> 入口与方向见 `README.md`；主线计划见 `real_rule_field_plan.md`。

## 主线

输入 → 模态 → 算子①（读）→ 统一 token 场/小家伙NSML（动态神经元/动态突触）→ 算子②（主干）→ 高置信输出 → 反向写回记忆模态 → 输出。

- 相元 = 不可再分割的基本定理/法则/规律/规则；在出厂静态权重里；不进 NSML 本子。
- 原始感知 + 接触/动作 + 世界反馈进同一个场，由慢循环学规则；不是喂 token 词表/分类头。
- 快循环在线、慢循环回放/ΔW/长剪；状态进 `state_dict`；写头可微。

## 当前真实进度

| 项 | 状态 |
|---|---|
| 规则场范围 | 按必学课程建：语言文字、数学/逻辑、图片/图形、音乐、视频、编程等；`RealRuleField` 只是物理子场 toy |
| 音乐子场 | music VQ tokens 进 flat field forward smoke；八度等价 raw-audio 3 seeds：v0 .710 → v1 **.858**，zero .530 / shuffled .473；**仍只一条规则，不是相元** |
| 统一场结构/码本 smoke | 有结构 smoke（`field.py`/`field_model.py`/`native_vq_tokenizer.py`）；非能力 |
| raw 感知+动作+反馈进场 | v0 .382；v1 1200 场景/60 epoch = .400/.804/.363（均值 .522，方差大）；v2 均值 .901 但 no_action .871，**动作几乎无贡献**；未学出接触规则/相元 |
| 符号规则归纳 | `real_rule_summary_v0` 8 条候选；手写感知+符号归纳，**不是场里学** |
| 静态相元 vs 后天相元 | **未解矛盾**：冻结权重写不进、NSML 不装相元；论文 §45.4 / 工作稿 §8 |
| 动态神经元 | T4h/k/l/o/p 硬 grow/prune 无增益；用户指出硬机制遗忘；T4s 软门控 exploratory 3 seeds .558 vs .517，**非完整 T4** |
| 动态突触 fast/slow | L1 field read/write 上无可见收益（v7–v10）；不能当动态突触证据 |
| T2/T3/T4/T5 | 未完整通过；旧账见历史 STATUS |
| 20M 试验底盘 | `T3UQVec` 继承 `T3ASharedFieldModel → NativeFieldSmall`：统一词表/序列/共享 GRU 已在；`nsml_pages` 是原型 NSML 页表；**持久 `field_ids` 活跃场/NSML 模态闭环未接**，3-seed/出厂未做 |
| 500M/出厂 | 未做/未完成 |
| 公开/发布/签名 | 未发布、未投稿、未签名、无 DOI |

## 明确不再做

- `L1 token-field read/write` N 长度刷分、40/42 与 235/245 池、crossmodal token readout、event readout、shared-head/适配器、写回 token 注意力、slow ΔW/长剪检索、原子表计数/结构校验当主线进展。
- 颜色/位置 5×5 沙盒线已停止。
- 不开新分类头/readout 刷分。

## 下一步

只做：**原始感知 + 接触/动作 + 世界反馈进同一个场，由慢循环总结不可再分规则**；先跑通最小 raw-field 规则学习，再用干预/跨场景留出验证。相元后天存放处未解，不假装解决；失败照记，不发布。

历史文档：`STATUS-history-toy.md`、`README-history-toy.md`。
