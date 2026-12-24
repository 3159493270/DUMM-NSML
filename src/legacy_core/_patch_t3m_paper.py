# -*- coding: utf-8 -*-
import hashlib, json, os, shutil, zipfile
from datetime import datetime, timezone, timedelta
ROOT = r"G:\DSH RUN\v41_nsml_min\DUMM_submission_20261223"
PKG = os.path.join(ROOT, "材料包")
COOP = r"G:\DSH RUN\v41_nsml_min\_coop"
PAPER = os.path.join(ROOT, "论文", "DUMM-论文-v2-审后.md")
ADD = os.path.join(COOP, "T3m-补充-20261223.md")
marker = "## 19. 审后新增：T3m 读四段 + cue 路由（结构推论，不是学习选段）"
paper = open(PAPER, encoding="utf-8").read()
if marker not in paper:
    body = open(ADD, encoding="utf-8").read()
    lines = body.splitlines()
    if lines and lines[0].startswith("# "): lines = lines[1:]
    body = "\n".join(("### " + l[3:] if l.startswith("## ") else l) for l in lines)
    paper = paper.rstrip() + f"""

---

{marker}

> 审后新增，未经甲/乙复审；不是新训练；不改变 T3c 学习选段未过；不发布。

{body}
"""
    open(PAPER, "w", encoding="utf-8").write(paper)
shutil.copyfile(PAPER, os.path.join(PKG, "论文", "DUMM-论文-v2-审后.md"))
shutil.copyfile(ADD, os.path.join(PKG, "证据", "T3", os.path.basename(ADD)))
src = os.path.join(COOP, "t3m_readall_route_results.md")
if os.path.exists(src):
    shutil.copyfile(src, os.path.join(PKG, "证据", "T3", os.path.basename(src)))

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
                      "source": old_src.get(rel, "post-swarm T3m addendum")})
m["files"] = sorted(files, key=lambda x: x["path"])
m["file_count"] = len(m["files"]); m["total_bytes"] = sum(x["bytes"] for x in m["files"])
m["generated_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
m["t3m_addendum"] = {"paper_section": "§19", "reviewed_by_jia_yi": False,
                     "note": "T3m read-all + cue route is structural, not learned cue selection; not published"}
json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
zpath = os.path.join(PKG, "DUMM-材料包-20261223.zip")
if os.path.exists(zpath): os.remove(zpath)
with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for dirpath, _, names in os.walk(PKG):
        for n in sorted(names):
            p = os.path.join(dirpath, n); rel = os.path.relpath(p, PKG).replace("\\", "/")
            if rel == "DUMM-材料包-20261223.zip": continue
            z.write(p, rel)
print("paper_section19", marker in open(PAPER, encoding="utf-8").read())
print("files", m["file_count"], "bytes", m["total_bytes"], "zip", os.path.getsize(zpath), "zip_sha", sha256(zpath))
