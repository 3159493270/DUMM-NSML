# -*- coding: utf-8 -*-
"""E2c：写门控 toy（显式 NEED/NOWRITE cue；不含自主判断/rewrite）。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v36_write_head import TinyGPTWrite, write_seq, read_seq, load_data, WRITE, LABEL0, TEXT, CLS

OUT = os.path.join(HERE, "v38_e2c_gate_results.json")
NEED = 254; NO = 255


def key_seq(ids, typ): return list(ids) + [CLS], [typ] * len(ids) + [TEXT]


def cue_seq(ids, typ, cue): return list(ids) + [cue], [typ] * len(ids) + [TEXT]


def batch(rows, kind, cue=None):
    xs, ts, ys = [], [], []
    for ids, typ, lab in rows:
        if kind == "key": a, b = key_seq(ids, typ); y = LABEL0 + lab
        elif kind == "read": a, b = read_seq(LABEL0 + lab); b = [TEXT] * len(a); y = LABEL0 + lab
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
        for cue in (NEED, NO):
            Xw, Tw, Yw = batch(rows[:16], "write", cue)
            loss = F.cross_entropy(m.write_logits(Xw, Tw), Yw)
            opt2.zero_grad(); loss.backward(); opt2.step()
    m.eval(); gate_ok = 0; need_ok = 0; n_need = 0; always_skip_ne = 0; always_write_ne = 0
    with torch.no_grad():
        for ids, typ, lab in tes:
            y = LABEL0 + lab; gate_ok += 0; n_need += 1
            for cue in (NEED, NO):
                a, b = cue_seq(ids, typ, cue); x = torch.tensor([a]); t = torch.tensor([b])
                pred = int(m.write_logits(x, t).argmax())
                if cue == NEED:
                    wrote = pred != NO; gate_ok += int(wrote)
                    c, d = read_seq(pred); rx = torch.tensor([c]); rt = torch.tensor([d])
                    need_ok += int(int(m(rx, rt)[0, len(c) - 1, :].argmax()) == y)
                    always_write_ne += int(int(m(rx, rt)[0, len(c) - 1, :].argmax()) == y) if wrote else 0
                else:
                    gate_ok += int(pred == NO)
            # always_skip NEED 读回：不给 memory，只 CLS
            rx = torch.tensor([[CLS]]); rt = torch.tensor([[TEXT]])
            always_skip_ne += int(int(m(rx, rt)[0, 0, :].argmax()) == y)
    n = len(tes)
    return {"gate_dec": round(gate_ok / (2 * n), 3), "need_readback": round(need_ok / n, 3),
            "always_skip_need": round(always_skip_ne / n, 3), "always_write_need": round(always_write_ne / n, 3)}


def main():
    res = {"note": "E2c explicit-cue write gate toy; no autonomy/rewrite; not AGI", "seeds": []}
    for s in (0, 1, 2):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    res["mean"] = {k: round(sum(r[k] for r in res["seeds"]) / 3, 3) for k in res["seeds"][0]}
    g = res["mean"]["gate_dec"]; nr = res["mean"]["need_readback"]; sk = res["mean"]["always_skip_need"]; aw = res["mean"]["always_write_need"]
    res["passed_prereg"] = bool(g >= 0.90 and nr >= 0.75 and sk <= 0.50 and aw <= nr + 0.20)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"mean": res["mean"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
