# L1 片段实验演示包 v0（EXPERIMENTAL / 不是完整小家伙）

打包日期：2026-12-23
性质：**本地实验演示包**，不是发布版、不是完整 L1、不是统一场主干、不是“小家伙学会”。
不发布、不上传、不写评论、不申请 DOI。

## 里面有什么

- `weights/`：v10 共享 CNN 7 头学生的 3 个 seed 权重（276,360 参数）。
  - `atom_l1_unified_student_v10_seed20262871.pt`
  - `atom_l1_unified_student_v10_seed20262872.pt`
  - `atom_l1_unified_student_v10_seed20262873.pt`
- `results/`：
  - v10 学生结果（7 个片段阈值全过）
  - v10 家教卷 001 诊断（Q1A/B、Q2–Q11 12/12；Q12 未由视觉学生答）
  - v10 三 seeds 场桥（实际 atom 索引；11/11/12）
  - 验收总表、家教第一课、README/STATUS 快照
- `src/`：当次生成用的 Python 脚本快照（含所有 `atom_l1_*`、field 桥、家教卷、验收脚本）。
  - 依赖：Python、torch、numpy、Pillow、scikit-learn、Windows 字体；未锁定环境。
  - 这些脚本是研究脚本，不是安装包/服务；运行会重新生成数据和权重，可能较慢。

## 能声称什么

- v10 **独立 L1 学生**的 7 个片段阈值通过：
  - digit .9772 / operators .9933 / grapheme .9189 / initial .9122 /
    final .8908 / tone .9003 / graphic .9292（3 seeds holdout 均值）
- v10 家教卷 001（seed1，渲染等价物）：Q1A/B、Q2–Q11 **12/12**；
  Q12 未由视觉学生作答，总分不是 16。
- v10 三 seeds 场桥：12 个 atom 输出写入一个 `UnifiedTokenField`，
  得分 11/11/12；重载 exact。

## 不能声称什么

- 不能声称 **L1 整组通过**：验收总表 `L1_raw_to_atom_and_back.passed=false`，
  `overall_atom_learning_passed=false`。
- 不能声称 **小家伙 / 统一场主干学会**：v10 是独立共享 CNN，不是统一场主干；
  场桥是外挂映射，不是端到端。
- 不能声称数学/语言/图形理解：只覆盖数字/算符/字形/声母/韵母/声调/6 类合成图形；
  不含数学定理/法则、语言语法/词义、真实图形、学习型原生编码器。
- 不能声称 atom→raw 是“生成”：digit/operator/grapheme/graphic 重建 MSE
  几乎等于每类训练均值图，是条件均值重建。
- 不能声称 20M/500M 已训练成功：20M+ v28–v34 未过线；500M 未做。
- 不能发布/上传/写评论/申请 DOI。

## 怎么用

这是留档/复查包。进入 `src/` 后可按结果文件里的命令重跑，例如：

```bash
python atom_l1_unified_student_v10.py
python atom_tutor_exam_001_v10.py
python l1_v10_field_bridge_v2_allseeds.py
```

运行前先接受：**失败会重新出现，旧负结果不能用来挑好结果**；本包不提供“完整小家伙”入口。
