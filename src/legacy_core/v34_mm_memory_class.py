# -*- coding: utf-8 -*-
"""v34 多模态+memory token 同序列分类（受控真实图像/音频；非 AGI）。"""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from speak_v25 import aud_band, label_of

OUT = os.path.join(HERE, "v34_mm_memory_class_results.json")
WRITE = 250; QUERY = 251; MW, MK, MV, MQ = 4, 5, 6, 7; CLASS_BASE = 240; TEXT, IMG, AUD = 1, 2, 3


def img_tokens(path):
    a = np.asarray(Image.open(path).convert("L").resize((24, 24)), dtype=np.float32) / 255.0
    ids = []
    for idx in range(0, 16, 2):
        py, px = divmod(idx, 4); p = a[py * 6:(py + 1) * 6, px * 6:(px + 1) * 6]
        dx = float(np.abs(np.diff(p, axis=1)).mean()); dy = float(np.abs(np.diff(p, axis=0)).mean())
        orient = min(3, int(4 * dx / (dx + dy + 1e-9)))
        strength = min(1, int(2 * min(1.0, (dx + dy) * 8)))
        ids.append(idx * 8 + orient * 2 + strength)
    return ids, IMG


def aud_tokens(path):
    f = aud_band(path); ids = []
    for band in range(8):
        ids.append(128 + band * 4 + min(3, int(float(np.mean(f[band * 3:(band + 1) * 3])) * 4)))
    return ids, AUD


def load(split):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "dialogues_v12.jsonl"), encoding="utf-8") if l.strip()]
    out = {"image": [], "audio": []}
    for d in rows:
        if d["split"] != split or d["type"] == "text": continue
        if d["type"] == "image": ids, typ = img_tokens(os.path.join(ROOT, "materials_v12", "images", d["id"] + ".png"))
        else: ids, typ = aud_tokens(os.path.join(ROOT, "materials_v12", "audio", d["id"] + ".wav"))
        out[d["type"]].append((ids, typ, label_of(d)))
    return out


def build_memory(protos):  # protos: list of (ids, typ, lab)
    ids = [WRITE]; ty = [MW]
    for k, typ, lab in protos:
        ids += k; ty += [MK] * len(k); ids.append(CLASS_BASE + lab); ty.append(MV)
    return ids, ty


def make_seq(mem, qids, qtyp, full=True):
    if full:
        ids = list(mem[0]) + [QUERY] + list(qids)
        ty = list(mem[1]) + [MQ] + [MQ] * len(qids)
    else:
        ids = list(qids); ty = [qtyp] * len(qids)
    return ids, ty


def main():
    tr = load("train"); te = load("test")
    protos = {}
    for mode in ("image", "audio"):
        labs = sorted(set(lab for _, _, lab in tr[mode]))
        by = {}
        for ids, typ, lab in tr[mode]: by.setdefault(lab, (ids, typ, lab))
        protos[mode] = [by[l] for l in labs]
        print(mode, "labels", labs, "protos", len(protos[mode]), flush=True)
    res = {"note": "v34 multimodal real tokens + memory tokens classification; per-modality 3 classes; not AGI", "runs": {}}
    for mode in ("full", "no_memory"):
        accs = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
            mems = {mod: build_memory(protos[mod]) for mod in ("image", "audio")}
            def batch(rows, mod):
                xs, ts, ys, pos = [], [], [], []
                for ids, typ, lab in rows:
                    a, b = make_seq(mems[mod], ids, typ, full=(mode == "full"))
                    xs.append(a); ts.append(b); ys.append(CLASS_BASE + lab); pos.append(len(a) - 1)
                L = max(len(a) for a in xs)
                X = torch.full((len(xs), L), 252, dtype=torch.long); T = torch.zeros((len(xs), L), dtype=torch.long)
                for i, (a, b) in enumerate(zip(xs, ts)):
                    X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
                return X, T, torch.tensor(ys), torch.tensor(pos)
            bs = {mod: batch(tr[mod], mod) for mod in ("image", "audio")}
            for step in range(800):
                opt.zero_grad(); loss = 0.0
                for mod in ("image", "audio"):
                    x, t, y, pos = bs[mod]
                    logits = m(x, t)[torch.arange(len(x)), pos]
                    loss = loss + F.cross_entropy(logits, y)
                loss.backward(); opt.step()
            m.eval(); ok = n = 0
            with torch.no_grad():
                for mod in ("image", "audio"):
                    x, t, y, pos = batch(te[mod], mod)
                    pred = m(x, t)[torch.arange(len(x)), pos].argmax(-1)
                    ok += int((pred == y).sum()); n += len(y)
            accs.append(round(ok / n, 3)); print(mode, seed, accs[-1], flush=True)
        res["runs"][mode] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
    res["passed_prereg"] = bool(res["runs"]["full"]["mean"] >= 0.80)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
