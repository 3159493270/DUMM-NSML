# -*- coding: utf-8 -*-
"""E2g：独立 rewrite_head（反馈-only，测试无正确标签）。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v36_write_head import TinyGPTWrite, read_seq, load_data, LABEL0, TEXT, CLS, D, V

OUT = os.path.join(HERE, "v42_e2g_results.json")
NEED = 254; NO = 255; ERR = 249


class TinyGPTWrite2(TinyGPTWrite):
    def __init__(self):
        super().__init__(); self.rewrite_head = nn.Linear(D, V)
    def rewrite_logits(self, ids, types):
        return self.rewrite_head(self.hidden(ids, types)[:, -1])


def key_seq(ids, typ): return list(ids) + [CLS], [typ] * len(ids) + [TEXT]
def cue_seq(ids, typ, cue): return list(ids) + [cue], [typ] * len(ids) + [TEXT]
def rewrite_seq(ids, typ, wrong): return list(ids) + [wrong, ERR], [typ] * len(ids) + [TEXT, TEXT]


def batch(rows, kind, cue=None):
    xs, ts, ys = [], [], []
    for ids, typ, lab in rows:
        if kind == "key": a, b = key_seq(ids, typ); y = LABEL0 + lab
        elif kind == "read": a, b = read_seq(LABEL0 + lab); b = [TEXT] * len(a); y = LABEL0 + lab
        elif kind == "rewrite":
            wrong = LABEL0 + (lab + 1 + int(torch.randint(0, 5, (1,)))) % 6
            a, b = rewrite_seq(ids, typ, wrong); y = LABEL0 + lab
        else:
            a, b = cue_seq(ids, typ, cue); y = LABEL0 + lab if cue == NEED else NO
        xs.append(a); ts.append(b); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((len(rows), L), 252, dtype=torch.long); T = torch.zeros((len(rows), L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys)


def train(seed):
    torch.manual_seed(seed); tr, te = load_data()
    trs = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in tr[mode]]
    tes = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in te[mode]]
    m = TinyGPTWrite2(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(800):
        rows = [trs[int(torch.randint(0, len(trs), (1,), generator=g))] for _ in range(32)]
        Xk, Tk, Y = batch(rows, "key"); Xr, Tr, Yr = batch(rows, "read")
        loss = F.cross_entropy(m(Xk, Tk)[:, -1, :], Y) + F.cross_entropy(m(Xr, Tr)[:, -1, :], Yr)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    for p in m.parameters(): p.requires_grad = False
    for p in m.write_head.parameters(): p.requires_grad = True
    opt2 = torch.optim.Adam(m.write_head.parameters(), lr=0.001); g2 = torch.Generator().manual_seed(seed + 2)
    for _ in range(800):
        rows = [trs[int(torch.randint(0, len(trs), (1,), generator=g2))] for _ in range(32)]
        for cue in (NEED, NO):
            Xw, Tw, Yw = batch(rows[:16], "write", cue)
            loss = F.cross_entropy(m.write_logits(Xw, Tw), Yw)
            opt2.zero_grad(); loss.backward(); opt2.step()
    for p in m.rewrite_head.parameters(): p.requires_grad = True
    opt3 = torch.optim.Adam(m.rewrite_head.parameters(), lr=0.001); g3 = torch.Generator().manual_seed(seed + 3)
    for _ in range(800):
        rows = [trs[int(torch.randint(0, len(trs), (1,), generator=g3))] for _ in range(32)]
        Xw, Tw, Yw = batch(rows, "rewrite")
        loss = F.cross_entropy(m.rewrite_logits(Xw, Tw), Yw)
        opt3.zero_grad(); loss.backward(); opt3.step()
    m.eval(); n = len(tes); init_ok = wrong = fixed = 0
    with torch.no_grad():
        for ids, typ, lab in tes:
            y = LABEL0 + lab
            a, b = cue_seq(ids, typ, NEED); pred = int(m.write_logits(torch.tensor([a]), torch.tensor([b])).argmax())
            c, d = read_seq(pred); got = int(m(torch.tensor([c]), torch.tensor([d]))[0, len(c) - 1, :].argmax())
            init_ok += int(got == y)
            if got != y:
                wrong += 1
                a2, b2 = rewrite_seq(ids, typ, pred)  # 只给 wrong + ERR，无正确标签
                corr = int(m.rewrite_logits(torch.tensor([a2]), torch.tensor([b2])).argmax())
                c2, d2 = read_seq(corr); got2 = int(m(torch.tensor([c2]), torch.tensor([d2]))[0, len(c2) - 1, :].argmax())
                fixed += int(got2 == y)
    return {"initial_acc": round(init_ok / n, 3), "wrong": wrong, "rewrite_fixed": fixed}


def main():
    res = {"note": "E2g separate rewrite head, feedback-only no true label at test; not AGI", "seeds": []}
    for s in (6, 7, 8):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    w = sum(r["wrong"] for r in res["seeds"]); f = sum(r["rewrite_fixed"] for r in res["seeds"])
    post = (w - f) / max(1, w)
    res["pooled_wrong"] = w; res["pooled_fixed"] = f; res["post_wrong_rate"] = round(post, 3)
    res["mean_initial_acc"] = round(sum(r["initial_acc"] for r in res["seeds"]) / 3, 3)
    res["no_rewrite_wrong_rate"] = 1.0 if w > 0 else 0.0
    res["passed_prereg"] = bool(post <= 0.60 and res["mean_initial_acc"] >= 0.75 and res["no_rewrite_wrong_rate"] >= 0.90)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"pooled_wrong": w, "pooled_fixed": f, "post_wrong_rate": round(post, 3),
                      "mean_initial_acc": res["mean_initial_acc"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
