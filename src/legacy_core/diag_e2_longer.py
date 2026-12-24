# -*- coding: utf-8 -*-
"""诊断 E2a：write head 训练步数 500→1500，是否稳定。"""
import os, sys, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v36_write_head import TinyGPTWrite, write_seq, read_seq, load_data, WRITE, LABEL0, TEXT, CLS

for seed in (0, 1, 2):
    torch.manual_seed(seed); tr, te = load_data(); m = TinyGPTWrite(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 1); trs = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in tr[mode]]
    for _ in range(1500):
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
    wt = rt = 0
    with torch.no_grad():
        for ids, typ, lab in te_s:
            y = LABEL0 + lab; a, b = write_seq(ids, typ)
            x = torch.tensor([a + [252] * (16 - len(a))]); t = torch.tensor([b + [0] * (16 - len(b))])
            pred = int(m.write_logits(x, t).argmax()); wt += int(pred == y)
            c, d = read_seq(pred); rx = torch.tensor([c + [252] * (16 - len(c))]); rr = torch.tensor([d + [0] * (16 - len(d))])
            rt += int(int(m(rx, rr)[0, len(c) - 1, :].argmax()) == y)
    print("seed", seed, "write_acc", round(wt / len(te_s), 3), "read_back", round(rt / len(te_s), 3), flush=True)
