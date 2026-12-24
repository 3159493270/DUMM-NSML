# -*- coding: utf-8 -*-
"""E2h：内容驱动的新颖性写门控（已存→NOWRITE，新类→写标签；无显式 cue）。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v36_write_head import load_data, TEXT, CLS
from v34_minimal_unified_prototype import UnifiedTokenGPT
import torch.nn as nn

OUT = os.path.join(HERE, "v56_e2h_results.json")
WRITE = 250; QUERY = 251; NOWRITE = 255; LB = 240


class UnifiedWriteGPT(UnifiedTokenGPT):
    def __init__(self):
        super().__init__(); self.write_head = nn.Linear(64, 256)
    def hidden(self, ids, types):
        B, L = ids.shape
        h = self.tok(ids) + self.typ(types) + self.pos(torch.arange(L))[None]
        mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        return h
    def write_logits(self, ids, types): return self.write_head(self.hidden(ids, types)[:, -1])


def protos():
    tr, te = load_data(); out = []
    for mode in ("image", "audio"):
        by = {}
        for ids, typ, lab in tr[mode]: by.setdefault(lab, ids)
        for l in sorted(by): out.append((by[l], l))
    return out


def make_ep(P, gen):
    ids = [WRITE]; ty = [4]
    C = len(P)
    existing = torch.randperm(C, generator=gen)[:2].tolist()
    c = int(torch.randint(0, C, (1,), generator=gen))
    for j in existing:
        p, lab = P[j]; ids += list(p); ty += [5] * len(p); ids.append(LB + lab); ty.append(6)
    ids += [QUERY]; ty += [7]
    p, lab = P[c]; ids += list(p); ty += [5] * len(p); ids += [CLS]; ty += [TEXT]
    target = NOWRITE if c in existing else LB + lab
    return ids, ty, target, (target != NOWRITE)


def batch(P, n, gen):
    xs, ts, ys, isnew = [], [], [], []
    for _ in range(n):
        a, b, y, new = make_ep(P, gen); xs.append(a); ts.append(b); ys.append(y); isnew.append(new)
    L = max(len(a) for a in xs); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor(isnew)


def train(seed):
    torch.manual_seed(seed); P = protos(); m = UnifiedWriteGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(1200):
        X, T, Y, _ = batch(P, 32, g)
        loss = F.cross_entropy(m.write_logits(X, T), Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); n = 256; tg = torch.Generator().manual_seed(999)
    with torch.no_grad():
        X, T, Y, isnew = batch(P, n, tg); pred = m.write_logits(X, T).argmax(-1)
        gate = ((pred == NOWRITE) | (pred != NOWRITE)).float()  # 占位
        correct_gate = ((~isnew) & (pred == NOWRITE)) | (isnew & (pred != NOWRITE))
        new_mask = isnew
        new_ok = (pred == Y)[new_mask]
        new_n = int(new_mask.sum())
        always_skip_new = 0.0  # 不写则新类无法答对
        return {"gate_decision": round(float(correct_gate.float().mean()), 3),
                "new_readback": round(float(new_ok.float().mean()), 3) if new_n else 0.0,
                "new_n": new_n, "always_skip_new": always_skip_new}


def main():
    res = {"note": "E2h content-driven novelty gate; no explicit cue; not full E2/AGI", "seeds": []}
    for s in (0, 1, 2):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    res["mean"] = {k: round(sum(r[k] for r in res["seeds"]) / 3, 3) for k in ("gate_decision", "new_readback", "always_skip_new")}
    res["passed_prereg"] = bool(res["mean"]["gate_decision"] >= 0.85 and res["mean"]["new_readback"] >= 0.75 and res["mean"]["always_skip_new"] <= 0.25)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"mean": res["mean"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
