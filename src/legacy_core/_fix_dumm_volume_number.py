# -*- coding: utf-8 -*-
import hashlib, json, os, zipfile
from datetime import datetime, timezone, timedelta
ROOT = r"G:\DSH RUN\v41_nsml_min\DUMM_submission_20261223"
PKG = os.path.join(ROOT, "材料包")
paths = [
    os.path.join(ROOT, "论文", "DUMM-论文-v2-审后.md"),
    os.path.join(PKG, "论文", "DUMM-论文-v2-审后.md"),
    os.path.join(PKG, "README-材料包.md"),
    os.path.join(ROOT, "审稿", "新增附录-待审-原话卷.md"),
    os.path.join(PKG, "审稿", "新增附录-待审-原话卷.md"),
]
for p in paths:
    s = open(p, encoding="utf-8").read()
    s = s.replace("## 12. R·Earl 的暴论 / 理念主张", "## 13. R·Earl 的暴论 / 理念主张")
    s = s.replace("§12 R·Earl", "§13 R·Earl")
    s = s.replace("`§12`", "`§13`")
    open(p, "w", encoding="utf-8").write(s)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

mp = os.path.join(PKG, "manifest.json")
m = json.load(open(mp, encoding="utf-8"))
m["post_review_addendum"]["paper_section"] = "§13"
files = []
for dirpath, _, names in os.walk(PKG):
    for n in sorted(names):
        p = os.path.join(dirpath, n)
        rel = os.path.relpath(p, PKG).replace("\\", "/")
        if rel in ("manifest.json", "DUMM-材料包-20261223.zip"):
            continue
        files.append({"path": rel, "bytes": os.path.getsize(p), "sha256": sha256(p),
                      "source": next((e.get("source", "") for e in m["files"] if e.get("path") == rel), "post-patch")})
m["files"] = sorted(files, key=lambda x: x["path"])
m["file_count"] = len(m["files"]); m["total_bytes"] = sum(x["bytes"] for x in m["files"])
m["generated_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
z = os.path.join(PKG, "DUMM-材料包-20261223.zip")
if os.path.exists(z): os.remove(z)
with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED) as zz:
    for dirpath, _, names in os.walk(PKG):
        for n in sorted(names):
            p = os.path.join(dirpath, n)
            rel = os.path.relpath(p, PKG).replace("\\", "/")
            if rel == "DUMM-材料包-20261223.zip": continue
            zz.write(p, rel)
print("paper_bytes", os.path.getsize(paths[0]), "section13", "## 13. R·Earl" in open(paths[0], encoding="utf-8").read())
print("section12_count", open(paths[0], encoding="utf-8").read().count("## 12."))
print("files", m["file_count"], "bytes", m["total_bytes"], "zip", os.path.getsize(z), "zip_sha", sha256(z))
