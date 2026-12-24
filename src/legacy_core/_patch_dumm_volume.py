# -*- coding: utf-8 -*-
"""Post-swarm patch: append R-Earl 原话卷 to final paper and rebuild material package."""
import hashlib, json, os, re, shutil, zipfile
from datetime import datetime, timezone, timedelta

ROOT = r"G:\DSH RUN\v41_nsml_min\DUMM_submission_20261223"
PKG = os.path.join(ROOT, "材料包")
PAPER = os.path.join(ROOT, "论文", "DUMM-论文-v2-审后.md")
VOL = os.path.join(ROOT, "理念主张", "R-Earl-暴论理念主张卷-20261223.md")
PKG_PAPER = os.path.join(PKG, "论文", "DUMM-论文-v2-审后.md")
PKG_VOL = os.path.join(PKG, "理念主张", "R-Earl-暴论理念主张卷-20261223.md")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main():
    paper = open(PAPER, encoding="utf-8").read()
    vol = open(VOL, encoding="utf-8").read()
    marker = "## 12. R·Earl 的暴论 / 理念主张 / 指导意见（原话卷）"
    if marker not in paper:
        body = vol
        # drop the volume H1, nest headings one level
        lines = body.splitlines()
        if lines and lines[0].startswith("# "):
            lines = lines[1:]
        body = "\n".join(("### " + l[3:] if l.startswith("## ") else "#### " + l[4:] if l.startswith("### ") else l) for l in lines)
        add = f"""

---

{marker}

> **审后新增附录（2026-12-23）**：本节是 R·Earl 的暴论、理念主张、指导意见原话卷，按“原话一字不改”收录，来源见文末。**这不是实验证据，不是审稿人甲/乙已审过的部分**；主张/信念不能写成结论。论文正文的技术结论仍以 T2/T3/T4/T5 报告与证据清单为准。
> 每条由助手补注“底层原理/痛点/落点/现状”，补注不是 R·Earl 原话。后续他继续口述，按同一格式追加。

{body}
"""
        paper = paper.rstrip() + add
        open(PAPER, "w", encoding="utf-8").write(paper)
    # ensure package paper is updated
    os.makedirs(os.path.join(PKG, "论文"), exist_ok=True)
    os.makedirs(os.path.dirname(PKG_VOL), exist_ok=True)
    shutil.copyfile(PAPER, PKG_PAPER)
    shutil.copyfile(VOL, PKG_VOL)
    # add an explicit pending-review note
    note = os.path.join(ROOT, "审稿", "新增附录-待审-原话卷.md")
    if not os.path.exists(note):
        open(note, "w", encoding="utf-8").write(
            "# 新增附录待审：R·Earl 暴论/理念主张/指导意见原话卷（2026-12-23）\n\n"
            "> 审后新增附录，**未送审稿人甲/乙，也未被他们审过**。下一轮审稿必须覆盖。\n\n"
            "- 附录：`论文/DUMM-论文-v2-审后.md` §12；原文卷：`理念主张/R-Earl-暴论理念主张卷-20261223.md`。\n"
            "- 内容：R·Earl 原话（主张/信念/指导意见）+ 助手补注（底层原理/痛点/落点/现状）。\n"
            "- 红线：AGI 信念不得写成结论；脑科学/神经学/生物学不得写成已验证；视觉/眨眼/触景生情不得写成已做；T5 不得写成真大模型；身份不得写成已签；不发布。\n"
            "- 审稿意见甲乙未覆盖本节；本节只作主张/动机，不作实验证据。\n")
    # copy note to package review dir
    os.makedirs(os.path.join(PKG, "审稿"), exist_ok=True)
    shutil.copyfile(note, os.path.join(PKG, "审稿", "新增附录-待审-原话卷.md"))
    # README addendum
    readme = os.path.join(PKG, "README-材料包.md")
    txt = open(readme, encoding="utf-8").read()
    add_readme = """

---

## 审后新增附录（2026-12-23）：R·Earl 原话卷

- `论文/DUMM-论文-v2-审后.md` 已追加 **§12 R·Earl 的暴论 / 理念主张 / 指导意见（原话卷）**。
- 原话卷副本：`理念主张/R-Earl-暴论理念主张卷-20261223.md`。
- **该卷是审后新增，未送审稿人甲/乙，未再重审；只作主张/信念/动机，不作实验证据。**
- 增补说明：`审稿/新增附录-待审-原话卷.md`。
- 文件数、bytes、sha256 以 manifest.json 重算为准；zip 已重建。
"""
    if "审后新增附录（2026-12-23）：R·Earl 原话卷" not in txt:
        txt = txt.rstrip() + add_readme
        open(readme, "w", encoding="utf-8").write(txt)
    # rebuild manifest from files in package (exclude manifest & zip)
    old = json.load(open(os.path.join(PKG, "manifest.json"), encoding="utf-8"))
    src_map = {e.get("path"): e.get("source", "") for e in old.get("files", [])}
    files = []
    for dirpath, _, names in os.walk(PKG):
        for n in sorted(names):
            p = os.path.join(dirpath, n)
            rel = os.path.relpath(p, PKG).replace("\\", "/")
            if rel in ("manifest.json", "DUMM-材料包-20261223.zip"):
                continue
            source = src_map.get(rel)
            if not source:
                if rel.startswith("理念主张/"):
                    source = "generated: R·Earl 原话卷（R-Earl-暴论理念主张卷-20261223.md）"
                elif rel == "审稿/新增附录-待审-原话卷.md":
                    source = "generated: 审后新增说明"
                else:
                    source = "generated/copied in post-swarm patch"
            files.append({"path": rel, "bytes": os.path.getsize(p), "sha256": sha256(p), "source": source})
    old["files"] = sorted(files, key=lambda x: x["path"])
    old["file_count"] = len(old["files"])
    old["total_bytes"] = sum(x["bytes"] for x in old["files"])
    old["generated_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    old["manifest_note"] = "manifest.json 自身与 DUMM-材料包-20261223.zip 不在 files 列表；files 含 README 等全部包内文件。"
    old["post_review_addendum"] = {
        "title": "R·Earl 暴论/理念主张/指导意见原话卷",
        "paper_section": "§12",
        "source": "理念主张/R-Earl-暴论理念主张卷-20261223.md",
        "reviewed_by_jia_yi": False,
        "note": "审后新增、未再送审；只作主张/信念，不作实验证据；不发布。"}
    json.dump(old, open(os.path.join(PKG, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # rebuild zip (include manifest, all files except old zip)
    zpath = os.path.join(PKG, "DUMM-材料包-20261223.zip")
    if os.path.exists(zpath):
        os.remove(zpath)
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, names in os.walk(PKG):
            for n in sorted(names):
                p = os.path.join(dirpath, n)
                rel = os.path.relpath(p, PKG).replace("\\", "/")
                if rel == "DUMM-材料包-20261223.zip":
                    continue
                z.write(p, rel)
    print("paper_has_volume", marker in open(PAPER, encoding="utf-8").read())
    print("paper_bytes", os.path.getsize(PAPER), "package_paper_bytes", os.path.getsize(PKG_PAPER))
    print("package_files", old["file_count"], "package_bytes", old["total_bytes"], "zip_bytes", os.path.getsize(zpath))
    print("zip_sha256", sha256(zpath))
    print("manifest_sha256", sha256(os.path.join(PKG, "manifest.json")))

if __name__ == "__main__":
    main()
