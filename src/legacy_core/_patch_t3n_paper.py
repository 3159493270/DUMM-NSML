# -*- coding: utf-8 -*-
import hashlib, json, os, shutil, zipfile
from datetime import datetime, timezone, timedelta
ROOT = r"G:\DSH RUN\v41_nsml_min\DUMM_submission_20261223"
PKG = os.path.join(ROOT, "材料包")
COOP = r"G:\DSH RUN\v41_nsml_min\_coop"
PAPER = os.path.join(ROOT, "论文", "DUMM-论文-v2-审后.md")
ADD = os.path.join(COOP, "T3n-补充-20261223.md")
marker = "## 20. 审后新增：T3n T3f 读出 + cue 路由实际测试（过，但非学习选段）"
paper = open(PAPER, encoding="utf-8").read()
if marker not in paper:
    body = open(ADD, encoding="utf-8").read()
    lines = body.splitlines()
    if lines and lines[0].startswith("# "): lines = lines[1:]
    body = "\n".join(("### " + l[3:] if l.startswith("## ") else l) for l in lines)
    paper = paper.rstrip() + f"""

---

{marker}

> 审后新增，未经甲/乙复审；T3n 是结构性结果，学习选段仍未过；不发布。

{body}
"""
    open(PAPER, "w", encoding="utf-8").write(paper)
shutil.copyfile(PAPER, os.path.join(PKG, "论文", "DUMM-论文-v2-审后.md"))
shutil.copyfile(ADD, os.path.join(PKG, "证据", "T3", os.path.basename(ADD)))
for ext in ("md", "json"):
    src = os.path.join(COOP, f"t3n_t3f_route_results.{ext}")
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(PKG, "证据", "T3", os.path.basename(src)))
for srcname in ("t3n_t3f_route.py", "t3n_t3f_route_pre_registration.md"):
    src = os.path.join(COOP, srcname)
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(PKG, "代码", srcname))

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
                      "source": old_src.get(rel, "post-swarm T3n addendum")})
m["files"] = sorted(files, key=lambda x: x["path"])
m["file_count"] = len(m["files"]); m["total_bytes"] = sum(x["bytes"] for x in m["files"])
m["generated_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
m["t3n_addendum"] = {"paper_section": "§20", "reviewed_by_jia_yi": False,
                     "note": "T3n read-all + cue route passed actual; deterministic route not learned cue selection; not published"}
json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
zpath = os.path.join(PKG, "DUMM-材料包-20261223.zip")
if os.path.exists(zpath): os.remove(zpath)
with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for dirpath, _, names in os.walk(PKG):
        for n in sorted(names):
            p = os.path.join(dirpath, n); rel = os.path.relpath(p, PKG).replace("\\", "/")
            if rel == "DUMM-材料包-20261223.zip": continue
            z.write(p, rel)
print("paper_section20", marker in open(PAPER, encoding="utf-8").read())
print("files", m["file_count"], "bytes", m["total_bytes"], "zip", os.path.getsize(zpath), "zip_sha", sha256(zpath))
