# 项目资产盘点 · 2026-12-24

> 盘点范围：`G:\DSH RUN\v41_nsml_min`。  
> 规则：旧账、负结果、权重、数据、论文证据不删；只清重复/过时文档；已实现项打 `[x]` 并用删除线杠掉，未实现项保留 `[ ]`。

## 1. 资产总览

| 资产 | 文件/体积 | 定位 | 处置 |
|---|---:|---|---|
| `unified_token_field_v0` | 1182 / 3955.8 MB | v5 统一场原型 + 大量 toy 结果/预注册 | **保留**（主线工作区） |
| `test_chassis_20m_seed2` | 28 / 102.4 MB | 20M 试验底盘：本体+NSML原型页表+手/刹车+测试面板 | **保留**；已加整车入口 `whole_car.py` |
| `_coop` | 4274 / 5111.3 MB | 共享工作底稿/依赖/历史试验 | **保留**（体积最大，不是成品包） |
| `教材` | 145 / 29.6 MB | 课程 feed（词典/诗词/散文/music_cards 等） | **保留** |
| `相元_原子表_v2` | 37 / 7.5 MB | 253 条候选原子表 + 结构校验 | **保留** |
| `DUMM_submission_20261223` | 471 / 6.7 MB | 论文/材料/证据主包（含材料包副本） | **保留**（主包） |
| `DUMM_submission_20261223_clean` | 23 / 2.8 MB | 干净提交包 + SHA | **保留**（只读发布候选） |
| `小家伙作战大屏` | 11 / 2.1 MB | 官方面板（视觉已重做；数据源待接新场） | **保留** |
| `archive` | 247 / 5.6 MB | 旧论文/旧版本/本次归档根目录旧文档 | **保留**（历史） |
| `paper4_submission`、`paper4_v2_20261222` | 61/0.5、35/1.2 MB | 旧论文阶段 | **旧阶段，不再作为主线**；保留 |
| `materials_v11`、`materials_v12` | 30/0.1、150/0.3 MB | 旧材料阶段 | **旧阶段，不再作为主线**；保留 |
| `release` | 32 / 1.2 MB | 旧 v0.1 L0 发布样机 | **旧样机，不是当前整车**；保留 |
| `weights_only` | 44 / 12.6 MB | 权重/检查点 | **保留** |
| `_preview` | 35 / 28 MB | 预览/发布骨架 | **保留** |
| `__pycache__` | 41 / 0.4 MB | 运行缓存 | 可删；本次未动 |

## 2. 已实现（打钩、杠掉）

以下为“确实有产物并通过对应测试”的实现项；**不代表整车/v5 完成**：

- [x] ~~统一 token 场结构/原生场 smoke~~ — `field.py`、`field_model.py`、`demo.py`、`atom_field_demo.py`；统一 flat field，无页表/无 caption。**只是 toy 结构。**
- [x] ~~20M 试验底盘：本体 + 小家伙NSML 原型页表 + 手写回/读 + 测试面板入口~~ — `test_chassis_20m_seed2/whole_car.py`；`--selftest` 通过（写 81=2/3，count 650→652），`/api/state` 可读，UTF-8 `/api/chat` 可读 81。**是试验底盘，不是 v5 整车/不是出厂。**
- [x] ~~原子表结构校验~~ — `相元_原子表_v2/validate_atoms_full.py`：253/253 结构通过，`errors=[]`。**只证明结构/字段合法，不证明来源正确或前沿完备；source 行级 verified=0。**
- [x] ~~音乐 native VQ token 进统一场 forward/reload smoke~~ — `music_field_forward_v0.py`；56 tokens，reload exact。
- [x] ~~旧根目录 41 份文档归档~~ — 移到 `archive/old_root_docs_20261220/`；不删内容。
- [x] ~~删除重复历史索引~~ — `unified_token_field_v0/README-history-toy.md`、`STATUS-history-toy.md` 已删（旧结果/负结果仍在各结果文件与 `archive`）。

## 3. 未实现（不能打钩）

- [x] ~~20M 试验底盘 `T3UQVec` 已继承统一场系：`T3A* → T3ASharedFieldModel → NativeFieldSmall`（统一词表/统一序列/共享 GRU；`nsml_pages` 是原型 NSML 页表）~~ — **不是从零接统一场**；`field_ids` 持久活跃场未接。
- [ ] 持久 `field_ids` / NSML 模态活跃场的读写闭环接进 20M（不是统一场容器本身）。
- [ ] 场里学相元：原始感知 + 接触/动作 + 世界反馈 → 慢循环学不可再分规则。raw-field v2 full .901 但 no_action .871（动作几乎无贡献）；音乐八度 v1 .858 只有一条规则；都不是相元。
- [ ] 快循环/慢循环闭环：回放、ΔW、长剪、动态神经元软门控；T4s 只是 exploratory，不是完整 T4。
- [ ] 规则场按必学课程：语言文字/数学/图片/音乐/视频/编程的原生规则大多未拆、未审、未学；`curriculum_rulefield_v0.md` 是清单不是成品。
- [ ] 静态相元 vs 后天相元存放处（架构级未解矛盾，主论文 §45.4 / 工作稿 §8）。
- [ ] 官方面板接 20M 数据源；真自然语言互动；训练好的 page/slot selector；同协议 3-seed full；干净出厂包。
- [ ] 论文 PDF 重新生成（Markdown/JSON/SHA 已同步，PDF 旧）。
- [ ] T2/T3/T4/T5 完整通过；20M/500M 整车/出厂。

## 4. 本次清理动作

- 旧根目录 41 份 `.md`（含旧 `README.md` 与 2026-12-20 阶段文档）→ `archive/old_root_docs_20261220/`。
- 删除 2 份重复历史索引：`README-history-toy.md`、`STATUS-history-toy.md`。
- 未删除：权重、数据、结果 JSON、预注册、负结果、论文证据、主包/干净包。

## 5. 入口

- 当前根入口：`README.md`
- 当前试验整车入口：`test_chassis_20m_seed2/whole_car.py`
- 当前 v5 工作区：[unified_token_field_v0/README.md](unified_token_field_v0/README.md)
- 当前状态：[unified_token_field_v0/STATUS.md](unified_token_field_v0/STATUS.md)
- 必学课程规则场清单：[unified_token_field_v0/curriculum_rulefield_v0.md](unified_token_field_v0/curriculum_rulefield_v0.md)
- 论文主包：[DUMM_submission_20261223/论文/DUMM-论文-v2-审后.md](DUMM_submission_20261223/论文/DUMM-论文-v2-审后.md)
