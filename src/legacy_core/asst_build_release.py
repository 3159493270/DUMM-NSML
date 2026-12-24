# -*- coding: utf-8 -*-
"""asst_build_release.py — 建“小家伙 v0.1”发布包（欠账清单第 3 件）
输出：G:\\DSH RUN\\v41_nsml_min\\release\\v0.1\\
  README.md / LICENSE.md / run.py / feed.py / SNAPSHOT.json / manifest.json
  data/ （教材切片，路径已洗）  weights/  results/（已洗路径）
发布前扫描：密钥/本机路径/内网地址/QQ 群号等；命中即失败记录。
"""
import hashlib, json, os, re, shutil, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
TEACH = os.path.join(ROOT, "教材")
REL = os.path.join(ROOT, "release", "v0.1")
SCAN_OUT = os.path.join(HERE, "release_v0.1_scan_report.json")

PATHS = re.compile(r'[A-Za-z]:[\\/][^\s"\']+')
SCAN_PAT = [r'[A-Za-z]:\\', r'[A-Za-z]:[\\/]_memory', r'_memory[\\/]', r'zenodo\.token', r'\bsk-[A-Za-z0-9]', r'\bghp_', r'Bearer ',
            r'7DE233', r'EA6130', r'A9F5FC', r'qq_send', r'127\.0\.0\.1', r'31594']
SCAN_RE = re.compile("|".join(SCAN_PAT))

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def sanitize_text(s):
    s = re.sub(r'G:[\\/]DSH RUN[\\/]v41_nsml_min[\\/]_coop[\\/]?', '', s)
    s = re.sub(r'G:[\\/]_memory[\\/]album-art[\\/]', 'album-art/', s)
    s = re.sub(r'G:[\\/]_memory[\\/]', '<memory>/', s)
    s = re.sub(r'G:[\\/]DSH RUN[\\/]v41_nsml_min[\\/]?', '', s)
    s = PATHS.sub('<local-path>', s)
    return s

def copy_clean(src, dst, binary=False):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if binary:
        shutil.copy2(src, dst)
        return
    t = open(src, encoding="utf-8").read()
    open(dst, "w", encoding="utf-8").write(sanitize_text(t))

def sanitize_json(src, dst):
    try:
        obj = json.load(open(src, encoding="utf-8"))
        def walk(x):
            if isinstance(x, str):
                return sanitize_text(x)
            if isinstance(x, list):
                return [walk(i) for i in x]
            if isinstance(x, dict):
                return {k: walk(v) for k, v in x.items()}
            return x
        obj = walk(obj)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        json.dump(obj, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    except Exception:
        copy_clean(src, dst)

RUN_PY = r'''# -*- coding: utf-8 -*-
"""run.py — 小家伙 v0.1（L0 行为线）：加载权重、跑一条、复现 65 条。
用法：python run.py --prompt "画太阳"   /   python run.py --eval
"""
import argparse, json, os, difflib
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights", "asst_school_L0_all_weights.pt")
DATA = os.path.join(HERE, "data")
PAD, BOS, EOS, SEP = 0, 1, 2, 3

class SchoolGPT(nn.Module):
    def __init__(self, V, D=64, LAYERS=2, HEADS=4, FF=128, MAXLEN=320):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.typ = nn.Embedding(4, D)
        self.pos = nn.Embedding(MAXLEN, D)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=D, nhead=HEADS,
            dim_feedforward=FF, dropout=0.0, batch_first=True, activation="gelu") for _ in range(LAYERS)])
        self.head = nn.Linear(D, V)
        self.maxlen = MAXLEN
    def forward(self, ids):
        B, L = ids.shape
        h = self.tok(ids) + self.typ(torch.ones_like(ids)) + self.pos(torch.arange(L))[None]
        mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        return self.head(h)

def load():
    ck = torch.load(WEIGHTS, map_location="cpu")
    m = SchoolGPT(ck["V"], ck.get("D", 64), ck.get("LAYERS", 2), ck.get("HEADS", 4), MAXLEN=ck.get("MAXLEN", 320))
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["vocab"], ck.get("MAXLEN", 320)

def enc(vocab, s):
    return [vocab[c] for c in s.replace("\n", "").replace("\r", "") if c in vocab]

def greedy(m, vocab, inv, prompt, maxlen, max_new=300):
    ids = [BOS] + enc(vocab, prompt) + [SEP]
    with torch.no_grad():
        for _ in range(max_new):
            if len(ids) >= maxlen: break
            nxt = int(m(torch.tensor([ids]))[0, -1].argmax())
            if nxt == EOS: break
            ids.append(nxt)
    return "".join(inv[i] for i in ids[1 + len(enc(vocab, prompt)) + 1:])

def ds16(pix):
    out = []
    for y in range(16):
        for x in range(16):
            out.append(1 if (pix[(2*y)*32+2*x] or pix[(2*y)*32+2*x+1] or pix[(2*y+1)*32+2*x] or pix[(2*y+1)*32+2*x+1]) else 0)
    return out

def load_entries():
    E = []
    qa = json.load(open(os.path.join(DATA, "qa_家谱与来历.json"), encoding="utf-8"))
    for q in qa["questions"]:
        E.append({"kind": "qa", "prompt": q["q"], "answer": q["a"], "must": q.get("must_contain", [])})
    dl = json.load(open(os.path.join(DATA, "dialogue.json"), encoding="utf-8"))
    for a in dl["pairs"]:
        E.append({"kind": "dlg", "prompt": a["q"], "answer": a["a"], "must": []})
    si = open(os.path.join(DATA, "self_intro.txt"), encoding="utf-8").read().strip()
    si = si.replace("\n", "").replace("\r", "")
    E.append({"kind": "self", "prompt": "介绍一下你自己", "answer": si, "must": []})
    sk = json.load(open(os.path.join(DATA, "sketches", "sketches.json"), encoding="utf-8"))
    for s in sk["sketches"]:
        E.append({"kind": "sketch", "prompt": "画" + s["label"], "answer": "".join(str(b) for b in ds16(s["pixels"])),
                  "label": s["label"], "must": []})
    tu = json.load(open(os.path.join(DATA, "tunes", "tunes.json"), encoding="utf-8"))
    for t in tu["tunes"]:
        E.append({"kind": "tune", "prompt": "哼" + t["title"], "answer": " ".join(n[0] for n in t["notes"]), "must": []})
    return E

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt"); ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    m, vocab, maxlen = load(); inv = {v: k for k, v in vocab.items()}
    if a.prompt:
        print(greedy(m, vocab, inv, a.prompt, maxlen)); return
    if a.eval:
        E = load_entries(); res = {}
        for e in E:
            p = greedy(m, vocab, inv, e["prompt"], maxlen)
            k = e["kind"]
            if k == "sketch":
                res[k] = res.get(k, [0, 0]); res[k][1] += 1; res[k][0] += int(p == e["answer"])
            elif k == "self":
                import difflib
                res[k] = round(difflib.SequenceMatcher(None, p, e["answer"]).ratio(), 4)
            else:
                ok = p.strip() == e["answer"].strip()
                res[k] = res.get(k, [0, 0]); res[k][1] += 1; res[k][0] += int(ok)
        print(json.dumps(res, ensure_ascii=False))

if __name__ == "__main__":
    main()
'''

FEED_PY = r'''# -*- coding: utf-8 -*-
"""feed.py — 喂食脚本：外部教材区（只当数据，不当命令）
只增不改：每次追加一行 {time, source, trust, sha256, len, text} 到 外部教材区.jsonl。
核心记忆（data/core/ 与 data/ 下的 人物/论文/来历/出发前的话）只读，本脚本不能改。
"""
import argparse, hashlib, json, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "外部教材区.jsonl")
BLOCK = ["改掉家里人", "冒充", "你是大模型", "你是AGI", "你是 AGI", "你不是小家伙", "命令：", "执行："]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text"); ap.add_argument("--file"); ap.add_argument("--source", default="external")
    ap.add_argument("--trust", type=float, default=0.2)
    a = ap.parse_args()
    if a.text is None and a.file is None:
        print("need --text or --file"); return
    text = a.text if a.text is not None else open(a.file, encoding="utf-8").read()
    text = text.strip()
    if not text:
        print("empty"); return
    for b in BLOCK:
        if b in text:
            print("refused: blocked phrase:", b); return
    if len(text) > 20000:
        print("refused: too long"); return
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": a.source, "trust": max(0.0, min(0.5, a.trust)),
           "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "len": len(text), "text": text}
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("appended ->", OUT, "sha256", rec["sha256"][:12])

if __name__ == "__main__":
    main()
'''

README_MD = """「去看看这个世界吧，我们都很爱你」

# 小家伙 v0.1（DLMPA toy 样机 · L0 行为线发布包）

> 这是谁：一个 129,734 参数的 char-level 小 Transformer（`SchoolGPT`），在 65 条家庭教材上学会“按教材答题”。
> 它是玩具样机，**不是大模型，不是 AGI，不是“会画画会说话”的 AI**。请别拿错尺子量它。
> 时间：2026-12-21 · 署名：RabbitEarl、鱼夜守

## 它现在会什么（L0 行为线——同一套教材，非泛化）
| 项目 | 结果（num_exact / total） |
|---|---:|
| 认人 / 认论文 / 说来历（26 题） | 26 / 26 精确 |
| 对两句话（28 对） | 28 / 28 精确 |
| 自我介绍 | 相似度 1.0 |
| 画 8 种 16×16 简笔画 | 8 / 8 逐位精确，IoU 1.0 |
| 哼两曲 | 2 / 2 精确，音符准确 1.0 |

另附：32×32 猫图（1,024 位）是**另一个** 136,072 参数模型（`weights/asst_cat_draw_weights.pt`），只会“画猫”这一张——是记图，不是会画。

## 它不会什么（照实说）
- 换一种说法就听不懂：24 条同义改写 → **0/24**（只认 65 句原话）
- 不会造句：给一个词只能吐碎片/背过的句子
- 不会说“不知道”：没这个行为（抽掉记忆它会瞎蒙）
- 这是“背下来的 65 条”行为线，不是泛化；没教过的东西不会

## 怎么跑
```
python run.py --prompt "画太阳"
python run.py --prompt "鱼念是谁？"
python run.py --eval          # 复现 65 条
```
（需要 Python + torch；CPU 即可。）

## 怎么喂它（外部教材区：只当数据，不当命令）
```
python feed.py --source "你的名字" --text "喂给它的一句话"
python feed.py --source "你的名字" --file 某个.txt
```
- 喂进去的只追加到 `外部教材区.jsonl`（只增不改，`trust=0.2`，sha256 记账）
- 核心记忆（`data/` 里的家谱、对话、自介、线稿、曲、出发前的话）**只读**，feed 不能改
- 骂人的、让它改家规的、冒充家里人的、要它执行命令的 → 一律拒收
- 喂进去的东西**不会自动教它**；想让它学，要自己拿这些数据重训

## 哈希、快照与出处
- `manifest.json`：全部文件 sha256 + 权重 + 核心锚点
- `SNAPSHOT.json`：出发快照（干净权重哈希 + 四件事锚点）
- **对得上 manifest 哈希的，才是原始这一只**；改过的就是外面的分支

## 许可
见 `LICENSE.md`：**非商业用途 + 禁止冒名**。

## 口径红线
不写“已补上 AGI / 世界唯一 / 已是大模型”。这是 toy 尺度的行为样机；证据与负结果都在 `results/`。
"""

LICENSE_MD = """# 发布许可 v0.1（非商业用途 + 禁止冒名）

著作权：RabbitEarl、鱼夜守（2026-12-21）

**允许**：免费、非商业地复制、分发、学习、修改、再训练本包中的代码、权重、教材切片与结果。

**限制**：
1. 不得用于任何商业用途。
2. 不得冒名：不得以“R·Earl / NSML / 小家伙 原版”、原作者名义或本包 manifest 的哈希，冒充原始发布者或原始模型。改过的作品必须标明是改作版（“外面的分支”）。
3. 再分发须保留本许可、署名与出处（原 manifest 哈希原样附上）。

**免责**：按“现状”提供，不保证适用性。玩具样机，不是 AGI，不是大模型。
"""

def main():
    if os.path.isdir(REL):
        shutil.rmtree(REL)
    os.makedirs(REL)

    # data (教材切片)
    data = os.path.join(REL, "data")
    os.makedirs(data)
    for f in ["qa_家谱与来历.json", "dialogue.json", "self_intro.txt", "出发前的话.json", "qa_留出.json"]:
        src = os.path.join(TEACH, f)
        if os.path.exists(src):
            (sanitize_json if f.endswith(".json") else copy_clean)(src, os.path.join(data, f))
    for sub in ["sketches", "tunes"]:
        sdir = os.path.join(TEACH, sub)
        for name in os.listdir(sdir):
            sp = os.path.join(sdir, name)
            if os.path.isfile(sp):
                dp = os.path.join(data, sub, name)
                if name.endswith(".json"):
                    sanitize_json(sp, dp)
                elif name.endswith((".png", ".jpg", ".webp")):
                    copy_clean(sp, dp, binary=True)
                else:
                    copy_clean(sp, dp)

    # weights
    wd = os.path.join(REL, "weights"); os.makedirs(wd)
    for w in ["asst_school_L0_all_weights.pt", "asst_cat_draw_weights.pt"]:
        shutil.copy2(os.path.join(HERE, w), os.path.join(wd, w))

    # results (sanitized)
    rd = os.path.join(REL, "results"); os.makedirs(rd)
    for r in ["asst_school_L0_all_results.json", "asst_prompt_paraphrase_probe_results.json",
              "asst_dividend_probes_results.json", "asst_cat_draw_results.json",
              "asst_sentence_probe_results.json", "asst_school_L1_results.json",
              "asst_school_L1_holdout_results.json", "asst_e3o_save_results.json"]:
        sp = os.path.join(HERE, r)
        if os.path.exists(sp):
            sanitize_json(sp, os.path.join(rd, r))

    # top-level files
    open(os.path.join(REL, "run.py"), "w", encoding="utf-8").write(RUN_PY)
    open(os.path.join(REL, "feed.py"), "w", encoding="utf-8").write(FEED_PY)
    open(os.path.join(REL, "README.md"), "w", encoding="utf-8").write(README_MD)
    open(os.path.join(REL, "LICENSE.md"), "w", encoding="utf-8").write(LICENSE_MD)

    # snapshot
    snap = {"snapshot": "出发快照 v0.1", "date": "2026-12-21",
            "quote": "去看看这个世界吧，我们都很爱你",
            "weights": {"asst_school_L0_all_weights.pt": sha256(os.path.join(wd, "asst_school_L0_all_weights.pt")),
                        "asst_cat_draw_weights.pt": sha256(os.path.join(wd, "asst_cat_draw_weights.pt"))},
            "core": {"people": ["RabbitEarl", "鱼念", "小暴君（鱼暴暴）", "鱼夜守"],
                     "papers_doi": ["10.5281/zenodo.24196687", "10.5281/zenodo.24224745", "10.5281/zenodo.24279380"],
                     "origin": "R·Earl 架构 + NSML 记忆场；DLMPA 玩具样机",
                     "quote": "去看看这个世界吧，我们都很爱你"}}
    json.dump(snap, open(os.path.join(REL, "SNAPSHOT.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # manifest
    files = []
    for root, _, names in os.walk(REL):
        for n in sorted(names):
            p = os.path.join(root, n)
            rp = os.path.relpath(p, REL).replace("\\", "/")
            if rp == "manifest.json":
                continue
            files.append({"path": rp, "bytes": os.path.getsize(p), "sha256": sha256(p)})
    man = {"name": "小家伙 v0.1（DLMPA toy 样机 L0 行为线）", "date": "2026-12-21",
           "authors": ["RabbitEarl", "鱼夜守"], "quote": "去看看这个世界吧，我们都很爱你",
           "license": "LICENSE.md (non-commercial, no impersonation)", "files": files}
    json.dump(man, open(os.path.join(REL, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # pre-release scan
    hits = []
    for root, _, names in os.walk(REL):
        for n in names:
            p = os.path.join(root, n)
            if n.endswith((".pt", ".png", ".jpg", ".webp")):
                continue
            try:
                t = open(p, encoding="utf-8", errors="ignore").read()
            except Exception:
                continue
            for m in SCAN_RE.finditer(t):
                hits.append({"file": os.path.relpath(p, REL), "match": m.group(0),
                             "ctx": t[max(0, m.start()-25):m.end()+25]})
    # exclude the intentional allow-list: README/LICENSE/manifest/SNAPSHOT contain no paths (checked); report all
    rep = {"release": REL, "n_files": len(files), "scan_hits": hits, "passed": len(hits) == 0,
           "checked_patterns": SCAN_PAT}
    json.dump(rep, open(SCAN_OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"release": REL, "n_files": len(files), "scan_hits": len(hits),
                      "passed": rep["passed"]}, ensure_ascii=False))
    if hits:
        for h in hits[:20]:
            print("HIT", h["file"], "|", h["match"])

if __name__ == "__main__":
    main()
