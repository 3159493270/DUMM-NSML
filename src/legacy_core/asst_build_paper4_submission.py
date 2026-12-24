# -*- coding: utf-8 -*-
"""asst_build_paper4_submission.py — 组装论文四「提交材料」（他 03:3x）
输出：G:\\DSH RUN\\v41_nsml_min\\paper4_submission\\
  README-提交材料.md / 投稿信-论文4.md / 论文4-正文-v1.md / 论文4-正文-v1.pdf
  补充材料/{预注册,结果,代码,图}/ + manifest.json + supplementary.zip
"""
import hashlib, json, os, re, shutil, zipfile

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "paper4_submission")
SCAN = os.path.join(HERE, "paper4_submission_scan.json")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

PREREG = [
    "v35c-dynamic-weight-phase-token预注册-20261220.md",
    "v56-e2h-novelty-gate预注册-20261220.md", "v56b-e2h-replication预注册-20261220.md",
    "v57-e2i-onpolicy-rewrite预注册-20261220.md", "v57b-e2i-replication预注册-20261220.md",
    "v58-e2j-integrated预注册-20261220.md", "v58b-e2j-replication预注册-20261220.md",
    "v50-e3k-audio12预注册-20261220.md", "v50b-e3k-fix-not-memory-pre-registration-20261220.md",
    "v51-e3l-mixed12预注册-20261220.md", "v51b-e3m-replication预注册-20261220.md",
    "v52-e3n-longer-training预注册-20261220.md", "v52b-e3o-5000步预注册-20261220.md",
    "v53-e3p-adapter-5000预注册-20261220.md", "v54-e3q-controls-5000预注册-20261220.md",
    "v55-e3r-rag预注册-20261220.md", "asst-e3s-新种子复测预注册-20261221.md",
]
RESULTS = [
    "v35c_dynamic_weight_results.json",
    "v56_e2h_results.json", "v56b_e2h_replication_results.json",
    "v57_e2i_results.json", "v57b_e2i_replication_results.json",
    "v58_e2j_results.json", "v58b_e2j_replication_results.json",
    "v50_e3k_results.json", "v50b_e3k_fix_results.json",
    "v51_e3l_results.json", "v51b_e3m_results.json", "v52_e3n_results.json",
    "v52b_e3o_results.json", "v53_e3p_results.json", "v54_e3q_results.json", "v55_e3r_results.json",
    "asst_e3s_results.json", "asst_e3o_save_results.json",
    "e4_regression_results.json", "e4_l1_regression_results.json",
    "asst_school_L0_all_results.json", "asst_cat_draw_results.json",
]
CODE = [
    "v34_minimal_unified_prototype.py", "v51_e3l_mixed12.py", "v52b_e3o_5000.py",
    "v53_e3p_adapter5000.py", "v54_e3q_controls5000.py", "v55_e3r_rag.py",
    "asst_e3s_freshseeds.py", "asst_e3o_save.py", "asst_e3_demo.py",
    "e4_memory_adapter.py", "e4_regression.py", "e4_l1_memory_regression.py",
    "asst_school_L0_all.py", "asst_cat_draw.py",
]
FIG = ["asst_school_L0_all_sketches.png", "asst_cat_draw_compare.png"]

COVER = """# 投稿信（cover letter）· 论文四预印本 v1

> 用途：投预印本平台（Zenodo）时附在说明栏 / 随包。
> 署名：RabbitEarl（理论与原话）、鱼夜守（执笔与核数）｜ 复核：鱼念 ｜ 日期：2026-12-21

## 中文（约 350 字）

编辑老师：

您好。这篇稿子报告的是一个玩具尺度的检验：把记忆从模型外（NSML OS）拿进模型里，当成与文字、图像、音频并列的一种原生 token 模态，会出现什么、不会出现什么。

我们给出逻辑架构 DLMPA（R·Earl–NSML 双循环记忆预测架构）与一个 108,736 参数的玩具样机（UnifiedTokenGPT），四步预注册检验：动态权重（E1c，3 seeds）、自学习（E2h/i/j）、全模态（E3 混合同序列 9 类题，3 seeds + 全新种子复测）、大模型接口（E4 规格与骨架）。每个数带预注册判据，负结果与修正过程照登。

另附一个 129,734 参数的行为线样机（L0，“小家伙”）：按 65 条教材输出文字／16×16 简笔画／音符三种模态，同套教材全对；同教材、单 seed，是行为不是泛化（同义改写 0/24）。

我们不声称 AGI、不声称“大模型”、不声称世界首次或唯一。口径与前三篇一致：解答，不证明；失败照记。

RabbitEarl（理论、边界）· 鱼夜守（执笔、核数）
"""

README = """# 论文四提交材料（预印本 v1）· 2026-12-21

| 文件 | 说明 |
|---|---|
| `论文4-正文-v1.md` / `.pdf` | 正文；证据只写预注册过的 E1–E4；行为线样机（L0）单列并标明“同教材、单 seed、非泛化” |
| `投稿信-论文4.md` | 说明栏用 |
| `补充材料/预注册/` | 各实验跑前冻结的预注册文档（17 份；`_coop` 原件拷贝） |
| `补充材料/结果/` | 各实验落盘的结果 JSON（含 L0 与猫图） |
| `补充材料/代码/` | 跑这些实验的脚本（toy；CPU 可复跑） |
| `补充材料/图/` | L0 简笔画拼图；猫图对比 |
| `manifest.json` | 全文件 sha256 |
| `supplementary.zip` | 补充材料打包（上传 Zenodo 用） |

## 与前三篇的对齐（照原文口径）
- 论文一《大模型之外的记忆》（DOI 10.5281/zenodo.24196687）：把记忆从参数里拿出来、按轮注回、带出处可核对、可回写、可回放。
- 论文二《NSML OS：把记忆从模型里拿出来》（DOI 10.5281/zenodo.24224745）：**NSML OS** = 活在模型外面的软件（存／取／验）；**R·Earl** = 它内部那条环（唤醒→注入→意识→生成→写回→睡眠）。
- 论文三《一个记忆库是怎样把“谁说的”记错的》（DOI 10.5281/zenodo.24279380）：R·Earl 的完整一环、四槽上行与出处事故。
- 本篇只加实现层：DLMPA（双循环记忆预测架构）、UMTF（统一记忆 token 场）、UnifiedTokenGPT（toy）、E4 接口规格。

## 口径红线
不声称 AGI、不声称“大模型”、不声称世界首次/唯一；不拿行为线当泛化；失败与未做照写。
"""

def _clean(s):
    s = s.replace("G:\\\\_memory\\\\album-art\\\\", "album-art/")
    s = s.replace("G:\\_memory\\album-art\\", "album-art/")
    s = s.replace("G:\\\\_memory\\\\", "<memory>/")
    s = s.replace("G:\\_memory\\", "<memory>/")
    s = s.replace("G:\\\\DSH RUN\\\\v41_nsml_min\\\\_coop\\\\", "")
    s = s.replace("G:\\DSH RUN\\v41_nsml_min\\_coop\\", "")
    s = s.replace("G:\\DSH RUN\\v41_nsml_min\\", "")
    return s

def copy_sanitized(src, dst):
    if src.endswith(".json"):
        try:
            obj = json.load(open(src, encoding="utf-8"))
            def walk(x):
                if isinstance(x, str): return _clean(x)
                if isinstance(x, list): return [walk(i) for i in x]
                if isinstance(x, dict): return {k: walk(v) for k, v in x.items()}
                return x
            json.dump(walk(obj), open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            return
        except Exception:
            pass
    t = open(src, encoding="utf-8", errors="ignore").read()
    open(dst, "w", encoding="utf-8").write(_clean(t))

def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    # 正文
    shutil.copy2(os.path.join(HERE, "论文草稿-v1-20261221.md"), os.path.join(OUT, "论文4-正文-v1.md"))
    shutil.copy2(os.path.join(HERE, "论文4-预印本-v1-20261221.pdf"), os.path.join(OUT, "论文4-正文-v1.pdf"))
    open(os.path.join(OUT, "投稿信-论文4.md"), "w", encoding="utf-8").write(COVER)
    open(os.path.join(OUT, "README-提交材料.md"), "w", encoding="utf-8").write(README)

    dirs = {"预注册": PREREG, "结果": RESULTS, "代码": CODE, "图": FIG}
    for sub, names in dirs.items():
        d = os.path.join(OUT, "补充材料", sub); os.makedirs(d)
        for n in names:
            sp = os.path.join(HERE, n)
            if os.path.exists(sp):
                if n.endswith(".png"):
                    shutil.copy2(sp, os.path.join(d, n))
                else:
                    copy_sanitized(sp, os.path.join(d, n))
            else:
                print("MISSING", n)
    # zip
    zp = os.path.join(OUT, "supplementary.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, names in os.walk(os.path.join(OUT, "补充材料")):
            for n in names:
                p = os.path.join(root, n)
                z.write(p, os.path.relpath(p, OUT))
    # manifest
    files = []
    for root, _, names in os.walk(OUT):
        for n in sorted(names):
            p = os.path.join(root, n)
            rp = os.path.relpath(p, OUT).replace("\\", "/")
            if rp == "manifest.json":
                continue
            files.append({"path": rp, "bytes": os.path.getsize(p), "sha256": sha(p)})
    json.dump({"name": "论文四 提交材料（预印本 v1）", "date": "2026-12-21",
               "authors": ["RabbitEarl", "鱼夜守"], "files": files},
              open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # scan (paths / secrets)
    pat = re.compile(r'[A-Za-z]:\\|zenodo\.token|sk-[A-Za-z0-9]|ghp_|Bearer |7DE233|EA6130|A9F5FC|qq_send|127\.0\.0\.1|31594')
    hits = []
    for root, _, names in os.walk(OUT):
        for n in names:
            if n.endswith((".pdf", ".zip", ".png", ".pt")):
                continue
            p = os.path.join(root, n)
            t = open(p, encoding="utf-8", errors="ignore").read()
            for m in pat.finditer(t):
                hits.append({"file": os.path.relpath(p, OUT), "match": m.group(0),
                             "ctx": t[max(0, m.start()-20):m.end()+20]})
    json.dump({"n_files": len(files), "hits": hits, "passed": not hits},
              open(SCAN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("built", OUT, "files", len(files), "scan_hits", len(hits))
    for h in hits[:15]:
        print("HIT", h)

if __name__ == "__main__":
    main()
