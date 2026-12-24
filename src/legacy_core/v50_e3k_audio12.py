# -*- coding: utf-8 -*-
"""E3k：12 带×4 档音频 token，单音频 3 类 memory-token 任务。"""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from speak_v25 import aud_band, label_of

OUT = os.path.join(HERE, "v50_e3k_results.json")
WRITE = 250; QUERY = 251; MW, MK, MV, MQ = 4, 5, 6, 7; LB = 240


def tok12(path):
    f = aud_band(path); ids = []
    for band in range(12):
        v = float(np.mean(f[band * 2:(band + 1) * 2]))
        ids.append(128 + band * 4 + min(3, int(v * 4)))
    return ids


def build(split):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "dialogues_v12.jsonl"), encoding="utf-8") if l.strip()]
    out = []
    for d in rows:
        if d["split"] != split or d["type"] != "audio": continue
        out.append((tok12(os.path.join(ROOT, "materials_v12", "audio", d["id"] + ".wav")), label_of(d)))
    return out


def protos():
    tr = build("train"); by = {}
    for ids, lab in tr: by.setdefault(lab, ids)
    return [by[l] for l in sorted(by)][:3]


def make_ep(P, gen, variant):
    C = len(P); mapping = torch.randperm(C, generator=gen).tolist(); c = int(torch.randint(0, C, (1,), generator=gen))
    ids = [WRITE]; ty = [MW]
    if variant == "corrupt":
        other = torch.randperm(C, generator=gen).tolist(); vals = [other[j] for j in range(C)]
    else:
        vals = [mapping[j] for j in range(C)]
    for j, p in enumerate(P):
        ids += list(p); ty += [MK] * len(p); ids.append(LB + vals[j]); ty.append(MV)
    ids += [QUERY] + list(P[c]); ty += [MQ] + [MQ] * len(P[c])
    return ids, ty, LB + mapping[c]


def batch(P, n, gen, variant):
    xs, ts, ys = [], [], []
    for _ in range(n):
        a, b, y = make_ep(P, gen, variant); xs.append(a); ts.append(b); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])


def run(variant, seed):
    torch.manual_seed(seed); P = protos(); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(1200):
        X, T, Y, pos = batch(P, 32, g, variant)
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999)
    with torch.no_grad():
        X, T, Y, pos = batch(P, 256, tg, variant); pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
        return float((pred == Y).float().mean())


def main():
    res = {"note": "E3k audio 12-band tokenizer single-modality; not full E3/AGI", "runs": {}}
    for variant in ("full", "no_memory", "corrupt"):
        accs = [round(run(variant, s), 3) for s in (0, 1, 2)]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; nm = res["runs"]["no_memory"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.90 and nm <= 0.35 and c <= 0.45)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
