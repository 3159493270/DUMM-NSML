# -*- coding: utf-8 -*-
import hashlib, json, os, shutil, zipfile
from datetime import datetime, timezone, timedelta
ROOT = r"G:\DSH RUN\v41_nsml_min\DUMM_submission_20261223"
PKG = os.path.join(ROOT, "材料包")
COOP = r"G:\DSH RUN\v41_nsml_min\_coop"
PAPER = os.path.join(ROOT, "论文", "DUMM-论文-v2-审后.md")
ADD = os.path.join(COOP, "T3k_T4q-补充-20261223.md")
marker = "## 17. 审后新增：T3k 两阶段选段 / T4q 动态神经元非线性映射（均失败）"
paper = open(PAPER, encoding="utf-8").read()
if marker not in paper:
    body = open(ADD, encoding="utf-8").read()
    lines = body.splitlines()
    if lines and lines[0].startswith("# "): lines = lines[1:]
    body = "\n".join(("### " + l[3:] if l.startswith("## ") else l) for l in lines)
    paper = paper.rstrip() + f"""

---

{marker}

> 审后新增，未经审稿人甲/乙复审；T3k 失败、T4q 失败；不改变 T3/T4 未过；不发布。

{body}
"""
    open(PAPER, "w", encoding="utf-8").write(paper)
shutil.copyfile(PAPER, os.path.join(PKG, "论文", "DUMM-论文-v2-审后.md"))
shutil.copyfile(ADD, os.path.join(PKG, "证据", "T3", os.path.basename(ADD)))
for tag in ("t3k_allmodal_twostage", "t4q_dyn_nonlinear"):
    for ext in ("md", "json", "py"):
        src = os.path.join(COOP, f"{tag}.{ext}")
        if os.path.exists(src):
            dst = os.path.join(PKG, "代码" if ext == "py" else "证据", "T3" if ext != "py" else "", os.path.basename(src))
            if ext == "py":
                dst = os.path.join(PKG, "代码", os.path.basename(src))
            else:
                dst = os.path.join(PKG, "证据", "T3" if tag.startswith("t3") else "T4", os.path.basename(src))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
for srcname in ("t3k_allmodal_twostage_pre_registration.md", "t4q_dyn_nonlinear_pre_registration.md"):
    src = os.path.join(COOP, srcname)
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(PKG, "证据", "T3" if srcname.startswith("t3") else "T4", srcname))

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
                      "source": old_src.get(rel, "post-swarm T3k/T4q addendum")})
m["files"] = sorted(files, key=lambda x: x["path"])
m["file_count"] = len(m["files"]); m["total_bytes"] = sum(x["bytes"] for x in m["files"])
m["generated_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
m["t3k_t4q_addendum"] = {"paper_section": "§17", "reviewed_by_jia_yi": False, "note": "T3k/T4q failed; cue select and dyn neuron still not passed; not published"}
json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
zpath = os.path.join(PKG, "DUMM-材料包-20261223.zip")
if os.path.exists(zpath): os.remove(zpath)
with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for dirpath, _, names in os.walk(PKG):
        for n in sorted(names):
            p = os.path.join(dirpath, n); rel = os.path.relpath(p, PKG).replace("\\", "/")
            if rel == "DUMM-材料包-20261223.zip": continue
            z.write(p, rel)
print("paper_section17", marker in open(PAPER, encoding="utf-8").read())
print("files", m["file_count"], "bytes", m["total_bytes"], "zip", os.path.getsize(zpath), "zip_sha", sha256(zpath))
