# -*- coding: utf-8 -*-
import hashlib, json, os, shutil, zipfile
from datetime import datetime, timezone, timedelta
ROOT = r"G:\DSH RUN\v41_nsml_min\DUMM_submission_20261223"
PKG = os.path.join(ROOT, "材料包")
COOP = r"G:\DSH RUN\v41_nsml_min\_coop"
PAPER = os.path.join(ROOT, "论文", "DUMM-论文-v2-审后.md")
ADD = os.path.join(COOP, "T3c_v3_v11-补充-20261223.md")
marker = "## 14. 审后新增：T3c v3–v11 全模态读出继续失败（未再送审）"
paper = open(PAPER, encoding="utf-8").read()
if marker not in paper:
    body = open(ADD, encoding="utf-8").read()
    lines = body.splitlines()
    if lines and lines[0].startswith("# "): lines = lines[1:]
    body = "\n".join(("### " + l[3:] if l.startswith("## ") else l) for l in lines)
    paper = paper.rstrip() + f"""

---

{marker}

> 审后新增，未经审稿人甲/乙复审；T3c v1–v11 均未过；不改变 T3 原生全模态未过结论。

{body}
"""
    open(PAPER, "w", encoding="utf-8").write(paper)
shutil.copyfile(PAPER, os.path.join(PKG, "论文", "DUMM-论文-v2-审后.md"))
os.makedirs(os.path.join(PKG, "证据", "T3"), exist_ok=True)
os.makedirs(os.path.join(PKG, "代码"), exist_ok=True)
shutil.copyfile(ADD, os.path.join(PKG, "证据", "T3", os.path.basename(ADD)))
for i in range(3, 12):
    for ext in ("md", "json", "py"):
        src = os.path.join(COOP, f"t3c_allmodal_read_v{i}.{ext}")
        if os.path.exists(src):
            dst = os.path.join(PKG, "证据" if ext == "md" else "代码", "T3" if ext == "md" else "", f"t3c_allmodal_read_v{i}.{ext}")
            # code lives in 代码 root; evidence md/json in 证据/T3
            if ext == "md":
                dst = os.path.join(PKG, "证据", "T3", os.path.basename(src))
            elif ext == "json":
                dst = os.path.join(PKG, "证据", "T3", os.path.basename(src))
            else:
                dst = os.path.join(PKG, "代码", os.path.basename(src))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
mp = os.path.join(PKG, "manifest.json")
m = json.load(open(mp, encoding="utf-8"))
old_src = {e.get("path"): e.get("source", "") for e in m.get("files", [])}
files = []
for dirpath, _, names in os.walk(PKG):
    for n in sorted(names):
        p = os.path.join(dirpath, n); rel = os.path.relpath(p, PKG).replace("\\", "/")
        if rel in ("manifest.json", "DUMM-材料包-20261223.zip"): continue
        files.append({"path": rel, "bytes": os.path.getsize(p), "sha256": sha256(p),
                      "source": old_src.get(rel, "post-swarm T3c v3-v11 addendum")})
m["files"] = sorted(files, key=lambda x: x["path"])
m["file_count"] = len(m["files"]); m["total_bytes"] = sum(x["bytes"] for x in m["files"])
m["generated_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
m["t3c_v3_v11_addendum"] = {"paper_section": "§14", "reviewed_by_jia_yi": False, "note": "审后新增；T3c v1-v11 均未过；不发布"}
json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
zpath = os.path.join(PKG, "DUMM-材料包-20261223.zip")
if os.path.exists(zpath): os.remove(zpath)
with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for dirpath, _, names in os.walk(PKG):
        for n in sorted(names):
            p = os.path.join(dirpath, n); rel = os.path.relpath(p, PKG).replace("\\", "/")
            if rel == "DUMM-材料包-20261223.zip": continue
            z.write(p, rel)
print("paper_section14", marker in open(PAPER, encoding="utf-8").read())
print("files", m["file_count"], "bytes", m["total_bytes"], "zip", os.path.getsize(zpath), "zip_sha", sha256(zpath))
