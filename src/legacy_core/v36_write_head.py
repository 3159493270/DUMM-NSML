# -*- coding: utf-8 -*-
"""E2a：write head + read path 最小闭环（不含 gate/rewrite；非 AGI）。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v35_dynamic_weight import TinyGPT, load_data, D, V, TEXT, CLS

OUT = os.path.join(HERE, "v36_write_head_results.json")
WRITE = 250; LABEL0 = 240


class TinyGPTWrite(TinyGPT):
    def __init__(self):
        super().__init__(use_lora=False); self.write_head = nn.Linear(D, V)
    def hidden(self, ids, types):
        B, L = ids.shape
        h = self.tok(ids) + self.typ(types) + self.pos(torch.arange(L))[None]
        mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
        for blk in self.blocks: h = blk(h, mask)
        return self.ln(h)
    def forward(self, ids, types): return self.head(self.hidden(ids, types))
    def write_logits(self, ids, types): return self.write_head(self.hidden(ids, types)[:, -1])


def write_seq(ids, typ):
    return list(ids) + [WRITE], [typ] * len(ids) + [TEXT]


def read_seq(token):
    return [token, CLS], [TEXT, TEXT]


def train(seed):
    torch.manual_seed(seed); tr, te = load_data(); m = TinyGPTWrite(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 1); trs = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in tr[mode]]
    for _ in range(500):
        xs, ts, ys, rxs, rts = [], [], [], [], []
        for _ in range(32):
            ids, typ, lab = trs[int(torch.randint(0, len(trs), (1,), generator=g))]
            a, b = write_seq(ids, typ); xs.append(a); ts.append(b); ys.append(LABEL0 + lab)
            c, d = read_seq(LABEL0 + lab); rxs.append(c); rts.append(d)
        L = max(len(a) for a in xs); X = torch.full((32, L), 252, dtype=torch.long); T = torch.zeros((32, L), dtype=torch.long)
        for i, (a, b) in enumerate(zip(xs, ts)):
            X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
        RX = torch.tensor(rxs); RT = torch.tensor(rts); Y = torch.tensor(ys)
        loss = F.cross_entropy(m.write_logits(X, T), Y) + F.cross_entropy(m(RX, RT)[:, -1, :], Y)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); te_s = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in te[mode]]
    controls = {"model_write": [], "script_write": [], "random_write": [], "no_write": []}
    with torch.no_grad():
        for ids, typ, lab in te_s:
            y = LABEL0 + lab; a, b = write_seq(ids, typ)
            x = torch.tensor([a + [252] * (16 - len(a))]); t = torch.tensor([b + [0] * (16 - len(b))])
            pred = int(m.write_logits(x, t).argmax())
            rng = torch.Generator().manual_seed(seed + lab + len(ids))
            rnd = LABEL0 + int(torch.randint(0, 6, (1,), generator=rng))
            for name, tok in (("model_write", pred), ("script_write", y), ("random_write", rnd)):
                c, d = read_seq(tok)
                rx = torch.tensor([c + [252] * (16 - len(c))]); rt = torch.tensor([d + [0] * (16 - len(d))])
                controls[name].append(int(int(m(rx, rt)[0, len(c) - 1, :].argmax()) == y))
            c, d = read_seq(CLS)  # no write: 只给 CLS；截掉多余 memory，实际用 [CLS] 本身
            rx = torch.tensor([[CLS] + [252] * 15]); rt = torch.tensor([[TEXT] + [0] * 15])
            controls["no_write"].append(int(int(m(rx, rt)[0, 0, :].argmax()) == y))
    return {k: round(sum(v) / len(v), 3) for k, v in controls.items()}


def main():
    res = {"note": "E2a write-head/read-path minimal; no gate/rewrite; not AGI", "seeds": []}
    for s in (0, 1, 2):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    res["mean"] = {k: round(sum(r[k] for r in res["seeds"]) / 3, 3) for k in res["seeds"][0]}
    mw = res["mean"]["model_write"]; nw = res["mean"]["no_write"]; rw = res["mean"]["random_write"]; sw = res["mean"]["script_write"]
    res["passed_prereg"] = bool(mw >= 0.75 and nw <= 0.50 and rw <= 0.50 and sw <= mw + 0.20)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"mean": res["mean"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
