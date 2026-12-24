# -*- coding: utf-8 -*-
"""E2e：隐式写门控（完整 key vs 截断 key[4+PAD]，无显式 cue）。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v36_write_head import TinyGPTWrite, read_seq, load_data, LABEL0, TEXT, CLS

OUT = os.path.join(HERE, "v40_e2e_results.json")
WRITE = 250; NOWRITE = 255; PAD = 252


def key_seq(ids, typ): return list(ids) + [CLS], [typ] * len(ids) + [TEXT]


def write_seq(ids, typ, trunc=False):
    if trunc:
        ids2 = list(ids[:4]) + [PAD] * 4; ty2 = [typ] * 4 + [0] * 4
    else:
        ids2 = list(ids); ty2 = [typ] * len(ids)
    return ids2 + [WRITE], ty2 + [TEXT]


def batch(rows, kind, trunc=False):
    xs, ts, ys = [], [], []
    for ids, typ, lab in rows:
        if kind == "key": a, b = key_seq(ids, typ); y = LABEL0 + lab
        elif kind == "read": a, b = read_seq(LABEL0 + lab); b = [TEXT] * len(a); y = LABEL0 + lab
        else:
            a, b = write_seq(ids, typ, trunc); y = LABEL0 + lab if not trunc else NOWRITE
        xs.append(a); ts.append(b); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((len(rows), L), PAD, dtype=torch.long); T = torch.zeros((len(rows), L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys)


def train(seed):
    torch.manual_seed(seed); tr, te = load_data()
    trs = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in tr[mode]]
    tes = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in te[mode]]
    m = TinyGPTWrite(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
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
        for trunc in (False, True):
            Xw, Tw, Yw = batch(rows[:16], "write", trunc)
            loss = F.cross_entropy(m.write_logits(Xw, Tw), Yw)
            opt2.zero_grad(); loss.backward(); opt2.step()
    m.eval(); n = len(tes); full_gate = trunc_gate = full_read = skip_read = always_write_read = 0
    with torch.no_grad():
        for ids, typ, lab in tes:
            y = LABEL0 + lab
            Xf, Tf, _ = batch([(ids, typ, lab)], "write", False)
            pf = int(m.write_logits(Xf, Tf).argmax())
            full_gate += int(pf != NOWRITE)
            c, d = read_seq(pf); rx = torch.tensor([c]); rt = torch.tensor([d])
            ok = int(int(m(rx, rt)[0, len(c) - 1, :].argmax()) == y)
            full_read += ok; always_write_read += ok if pf != NOWRITE else 0
            Xt, Tt, _ = batch([(ids, typ, lab)], "write", True)
            pt = int(m.write_logits(Xt, Tt).argmax())
            trunc_gate += int(pt == NOWRITE)
            # always_skip: 不给 memory，只 CLS
            rx = torch.tensor([[CLS]]); rt = torch.tensor([[TEXT]])
            skip_read += int(int(m(rx, rt)[0, 0, :].argmax()) == y)
    return {"gate_dec": round((full_gate + trunc_gate) / (2 * n), 3),
            "full_readback": round(full_read / n, 3), "always_skip": round(skip_read / n, 3),
            "always_write": round(always_write_read / n, 3)}


def main():
    res = {"note": "E2e implicit-structure write gate (full vs truncated key); no autonomous self-learning/rewrite; not AGI", "seeds": []}
    for s in (0, 1, 2):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    res["mean"] = {k: round(sum(r[k] for r in res["seeds"]) / 3, 3) for k in res["seeds"][0]}
    m = res["mean"]
    res["passed_prereg"] = bool(m["gate_dec"] >= 0.90 and m["full_readback"] >= 0.75 and m["always_skip"] <= 0.50 and m["always_write"] <= m["full_readback"] + 0.20)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"mean": m, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
