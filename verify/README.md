# 验证门槛（verify/）

本目录实现 **Gate 1（自动复现门）**。**Gate 2（研究门）** 见 [../JOIN_TEAM.md](../JOIN_TEAM.md)。

## 运行

```bash
python -m pip install -r requirements.txt
python verify/run_gate.py
```

可选：

```bash
python verify/run_gate.py --output my_gate_report.json
```

## Gate 1 检查什么

| 检查 | 含义 |
|---|---|
| required files / anti-leak | 论文、核心场代码、候选原子表、六场脚本存在；raw 答案 key **不在**公开仓 |
| frozen artifact hashes | 12 个冻结产物的 SHA-256 与 `release_manifest.json` 一致 |
| paper and DOI | 论文 PDF 合法且非空；Markdown 有公开预印本标记；README/CITATION/发布说明有 DOI |
| candidate atom table structure | 253 条候选原子表结构合法、无重复；**只证明结构，不证明来源/完备** |
| unified token field smoke | 7 模态 append → assert_unified → FieldModel forward → save/load |
| six rule-field scripts | 六个课程规则场脚本存在 |
| Python syntax | `src/` 下全部 `.py` 可解析 |

## Gate 1 不检查什么

- 不训练、不评分、不跑课程考试；
- 不证明相元、不证明 T2/T3/T4/T5 通过、不证明行动反馈有效；
- 不检查外部数据/权重（未随公开仓分发）；
- 不核验论文所有引用与文献（论文本身未做 Related Work）。

**通过 Gate 1 只说明：你拿到了未篡改的冻结包，并能跑通最小结构 smoke。**  
要加入团队，还必须过 Gate 2；维护者会用未公开的新 seeds / 变体复核。

## 文件

- `run_gate.py` — 自动门；
- `build_manifest.py` — 重新冻结时生成 manifest（普通 PR 不要改）；
- `expected.json` — 结构期望值；
- `release_manifest.json` — 12 个冻结产物哈希；
- `challenges/` — 提交新验证任务/复现的模板。

## 维护者说明

见 [MAINTAINER_GATE.md](MAINTAINER_GATE.md)。
