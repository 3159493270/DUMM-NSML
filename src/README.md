# 源码快照（冻结）

> 这里是从原工作目录复制的**文本源码/结果快照**，不是一键可复训包。  
> 权重、训练数据、图像/音频帧、raw 考试答案 key **不随公开仓分发**。

## 目录

- `unified_token_field/` — 统一 token 场 toy、编码器、六场规则场脚本、结果 JSON；
- `test_chassis_20m_seed2/` — 20M 试验底盘：`whole_car.py`、NSML 原型页表、手/刹车、测试面板、六场 state-summary 卷子；
- `atoms/` — 253 条候选相元表 + 结构校验；
- `legacy_core/` — T2–T5 / 旧线 Python 代码（历史代码，不是当前主线保证）。

## 运行边界

- 很多脚本直接 import `_coop` 内的历史模块；已放入 `src/legacy_core/` 部分源码，但数据/权重/依赖未完整打包；
- 很多脚本有 Windows 绝对路径（例如 `G:\DSH RUN\...`）与 `torch_directml` 依赖；在别的机器/CI 上不能直接重跑训练；
- Gate 1 只跑 `unified_token_field/field.py`、`field_model.py` 的无权重结构 smoke；
- 要复现 T2–T5 实验，先把环境/权重/数据/预注册放在 issue 里讨论，再按外部实验提交。

## 重量级资产

- 20M 试验底盘 checkpoint（约 100 MB）、其它 `.pt`、`.npz`、帧数据未纳入本仓；
- 原审计材料包见 [../evidence/DUMM-材料包-20261223.zip](../evidence/DUMM-材料包-20261223.zip)（历史附录；仍不是本次冻结发布的替代品）；
- 原工作目录快照与更完整文件不在公开仓里；如需，请在 issue 说明用途，由维护者评估。

## 许可

代码按 [Apache-2.0](../LICENSE)；文档/结果说明按 [CC BY 4.0](../PAPER_LICENSE.md)。
