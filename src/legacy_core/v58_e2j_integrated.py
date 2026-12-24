# -*- coding: utf-8 -*-
"""E2j：内容门控 + on-policy 反馈重写（6 类 toy；非 AGI）。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v36_write_head import load_data, TEXT, CLS

OUT = os.path.join(HERE, "v58_e2j_results.json")
WRITE = 250; QUERY = 251; NOWRITE = 255; ERR = 249; LB = 240


class UnifiedWriteGPT2(UnifiedTokenGPT):
    def __init__(self):
        super().__init__(); self.write_head = nn.Linear(64, 256); self.rewrite_head = nn.Linear(64, 256)
    def hidden(self, ids, types):
        B, L = ids.shape
        h = self.tok(ids) + self.typ(types) + self.pos(torch.arange(L))[None]
        mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        return h
    def write_logits(self, ids, types): return self.write_head(self.hidden(ids, types)[:, -1])
    def rewrite_logits(self, ids, types): return self.rewrite_head(self.hidden(ids, types)[:, -1])


def protos():
    tr, te = load_data(); out = []
    for mode in ("image", "audio"):
        by = {}
        for ids, typ, lab in tr[mode]: by.setdefault(lab, ids)
        for l in sorted(by): out.append((by[l], l, mode))
    return out


def make_ep(P, gen):
    C = len(P); existing = torch.randperm(C, generator=gen)[:2].tolist()
    c = int(torch.randint(0, C, (1,), generator=gen))
    ids = [WRITE]; ty = [4]
    for j in existing:
        p, lab, mode = P[j]; ids += list(p); ty += [5] * len(p); ids.append(LB + lab); ty.append(6)
    ids += [QUERY]; ty += [7]
    p, lab, mode = P[c]; ids += list(p); ty += [5] * len(p); ids += [CLS]; ty += [TEXT]
    target = NOWRITE if c in existing else LB + lab
    return ids, ty, target, (target != NOWRITE), p, (2 if mode == "image" else 3)


def batch(P, n, gen):
    rows = [make_ep(P, gen) for _ in range(n)]
    L = max(len(r[0]) for r in rows); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b, *_ ) in enumerate(rows):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor([r[2] for r in rows]), torch.tensor([r[3] for r in rows]), rows


def rewrite_batch(rows, wrongs):
    xs, ts, ys = [], [], []
    for (a, b, target, isnew, key, ktyp), wrong in zip(rows, wrongs):
        xs.append(list(key) + [wrong, ERR]); ts.append([ktyp] * len(key) + [TEXT, TEXT]); ys.append(target)
    L = max(len(x) for x in xs); X = torch.full((len(rows), L), 252, dtype=torch.long); T = torch.zeros((len(rows), L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys)


def train(seed):
    torch.manual_seed(seed); P = protos(); m = UnifiedWriteGPT2(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 1)
    for _ in range(1200):
        X, T, Y, isnew, _ = batch(P, 32, g)
        loss = F.cross_entropy(m.write_logits(X, T), Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    for p in m.parameters(): p.requires_grad = False
    # 收集 on-policy 重写错误样本（训练分布）
    gt = torch.Generator().manual_seed(seed + 2); tr_rows = []
    with torch.no_grad():
        for _ in range(400):
            X, T, Y, isnew, rows = batch(P, 16, gt)
            pred = m.write_logits(X, T).argmax(-1)
            for i, r in enumerate(rows):
                if r[3] and int(pred[i]) != int(Y[i]):
                    tr_rows.append((r, int(pred[i])))
    for p in m.rewrite_head.parameters(): p.requires_grad = True
    opt2 = torch.optim.Adam(m.rewrite_head.parameters(), lr=0.001); g2 = torch.Generator().manual_seed(seed + 3)
    if tr_rows:
        for _ in range(800):
            rs = [tr_rows[int(torch.randint(0, len(tr_rows), (1,), generator=g2))] for _ in range(min(32, len(tr_rows)))]
            X, T, Y = rewrite_batch([r[0] for r in rs], [r[1] for r in rs])
            loss = F.cross_entropy(m.rewrite_logits(X, T), Y)
            opt2.zero_grad(); loss.backward(); opt2.step()
    m.eval(); tg = torch.Generator().manual_seed(999)
    X, T, Y, isnew, rows = batch(P, 256, tg)
    with torch.no_grad():
        pred = m.write_logits(X, T).argmax(-1)
        gate = float((((~isnew) & (pred == NOWRITE)) | (isnew & (pred != NOWRITE))).float().mean())
        new_idx = isnew.nonzero(as_tuple=True)[0]
        init_ok = float((pred[new_idx] == Y[new_idx]).float().mean())
        wrong_idx = [int(i) for i in new_idx if int(pred[i]) != int(Y[i])]
        fixed = 0
        for i in wrong_idx:
            r = rows[i]; xr, trr, yr = rewrite_batch([r], [int(pred[i])])
            corr = int(m.rewrite_logits(xr, trr).argmax())
            fixed += int(corr == int(Y[i]))
        post_wrong = (len(wrong_idx) - fixed) / max(1, len(wrong_idx))
    return {"gate": round(gate, 3), "new_init": round(init_ok, 3), "new_wrong": len(wrong_idx),
            "rewrite_fixed": fixed, "post_wrong_rate": round(post_wrong, 3),
            "onpolicy_rows": len(tr_rows)}


def main():
    res = {"note": "E2j novelty gate + on-policy rewrite integrated toy; not AGI", "seeds": []}
    for s in (0, 1, 2):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    res["mean"] = {k: round(sum(r[k] for r in res["seeds"]) / 3, 3) for k in ("gate", "new_init", "post_wrong_rate")}
    w = sum(r["new_wrong"] for r in res["seeds"]); f = sum(r["rewrite_fixed"] for r in res["seeds"])
    res["pooled_wrong"] = w; res["pooled_fixed"] = f; res["pooled_post_wrong"] = round((w - f) / max(1, w), 3)
    res["passed_prereg"] = bool(res["mean"]["gate"] >= 0.85 and res["mean"]["new_init"] >= 0.75 and
                                res["pooled_post_wrong"] <= 0.60)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"mean": res["mean"], "pooled": [w, f, res["pooled_post_wrong"]], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
