# -*- coding: utf-8 -*-
"""E2b：base 预训（分类+read）后冻结，再训 write_head。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v36_write_head import TinyGPTWrite, write_seq, read_seq, load_data, WRITE, LABEL0, TEXT, CLS

OUT = os.path.join(HERE, "v37_e2b_results.json")


def key_seq(ids, typ): return list(ids) + [CLS], [typ] * len(ids) + [TEXT]


def batch_seq(rows, kind):
    xs, ts, ys = [], [], []
    for ids, typ, lab in rows:
        if kind == "key": a, b = key_seq(ids, typ)
        elif kind == "write": a, b = write_seq(ids, typ)
        else: a, b = read_seq(LABEL0 + lab); b = [TEXT] * len(a)
        xs.append(a); ts.append(b); ys.append(LABEL0 + lab)
    L = max(len(a) for a in xs); X = torch.full((len(rows), L), 252, dtype=torch.long); T = torch.zeros((len(rows), L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys)


def train(seed):
    torch.manual_seed(seed); tr, te = load_data()
    trs = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in tr[mode]]
    tes = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in te[mode]]
    m = TinyGPTWrite(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    # 阶段1：分类 + read
    for _ in range(800):
        rows = [trs[int(torch.randint(0, len(trs), (1,), generator=g))] for _ in range(32)]
        Xk, Tk, Y = batch_seq(rows, "key"); Xr, Tr, Yr = batch_seq(rows, "read")
        loss = F.cross_entropy(m(Xk, Tk)[:, -1, :], Y) + F.cross_entropy(m(Xr, Tr)[:, -1, :], Yr)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    def acc(X, T, Y, fn):
        with torch.no_grad(): return float((fn(X, T).argmax(-1) == Y).float().mean())
    Xk, Tk, Y = batch_seq(tes, "key"); base_acc = acc(Xk, Tk, Y, lambda x, t: m(x, t)[:, -1, :])
    Xr, Tr, Yr = batch_seq(tes, "read"); read_acc = acc(Xr, Tr, Yr, lambda x, t: m(x, t)[:, -1, :])
    # 阶段2：冻结 base，只训 write_head
    for p in m.parameters(): p.requires_grad = False
    for p in m.write_head.parameters(): p.requires_grad = True
    opt2 = torch.optim.Adam(m.write_head.parameters(), lr=0.001); g2 = torch.Generator().manual_seed(seed + 2)
    for _ in range(800):
        rows = [trs[int(torch.randint(0, len(trs), (1,), generator=g2))] for _ in range(32)]
        Xw, Tw, Yw = batch_seq(rows, "write")
        loss = F.cross_entropy(m.write_logits(Xw, Tw), Yw)
        opt2.zero_grad(); loss.backward(); opt2.step()
    Xw, Tw, Yw = batch_seq(tes, "write"); write_acc = float((m.write_logits(Xw, Tw).argmax(-1) == Yw).float().mean())
    # 读回：model write / script / random / no write
    controls = {"model_write": [], "script_write": [], "random_write": [], "no_write": []}
    with torch.no_grad():
        for ids, typ, lab in tes:
            y = LABEL0 + lab; a, b = write_seq(ids, typ)
            x = torch.tensor([a + [252] * (16 - len(a))]); t = torch.tensor([b + [0] * (16 - len(b))])
            pred = int(m.write_logits(x, t).argmax())
            rng = torch.Generator().manual_seed(seed + lab + len(ids)); rnd = LABEL0 + int(torch.randint(0, 6, (1,), generator=rng))
            for name, tok in (("model_write", pred), ("script_write", y), ("random_write", rnd)):
                c, d = read_seq(tok); rx = torch.tensor([c + [252] * (16 - len(c))]); rt = torch.tensor([d + [0] * (16 - len(d))])
                controls[name].append(int(int(m(rx, rt)[0, len(c) - 1, :].argmax()) == y))
            rx = torch.tensor([[CLS] + [252] * 15]); rt = torch.tensor([[TEXT] + [0] * 15])
            controls["no_write"].append(int(int(m(rx, rt)[0, 0, :].argmax()) == y))
    return {"base_acc": round(base_acc, 3), "read_acc": round(read_acc, 3), "write_acc": round(write_acc, 3),
            **{k: round(sum(v) / len(v), 3) for k, v in controls.items()}}


def main():
    res = {"note": "E2b pretrained base then frozen-base write head; no gate/rewrite; not AGI", "seeds": []}
    for s in (0, 1, 2):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    res["mean"] = {k: round(sum(r[k] for r in res["seeds"]) / 3, 3) for k in res["seeds"][0]}
    mw = res["mean"]["model_write"]
    res["passed_prereg"] = bool(res["mean"]["base_acc"] >= 0.75 and res["mean"]["write_acc"] >= 0.75 and
                                mw >= 0.75 and res["mean"]["no_write"] <= 0.50 and res["mean"]["random_write"] <= 0.50 and
                                res["mean"]["script_write"] <= mw + 0.20)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"mean": res["mean"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
