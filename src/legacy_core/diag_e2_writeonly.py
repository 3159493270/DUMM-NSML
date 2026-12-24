# -*- coding: utf-8 -*-
"""诊断 E2a：只训 write loss（去掉 read loss），看 write head 是否能学。"""
import os, sys, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v36_write_head import TinyGPTWrite, write_seq, load_data, LABEL0

for seed in (0, 1, 2):
    torch.manual_seed(seed); tr, te = load_data(); m = TinyGPTWrite(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 1); trs = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in tr[mode]]
    for step in range(800):
        xs, ts, ys = [], [], []
        for _ in range(32):
            ids, typ, lab = trs[int(torch.randint(0, len(trs), (1,), generator=g))]
            a, b = write_seq(ids, typ); xs.append(a); ts.append(b); ys.append(LABEL0 + lab)
        L = max(len(a) for a in xs); X = torch.full((32, L), 252, dtype=torch.long); T = torch.zeros((32, L), dtype=torch.long)
        for i, (a, b) in enumerate(zip(xs, ts)):
            X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
        loss = F.cross_entropy(m.write_logits(X, T), torch.tensor(ys))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); te_s = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in te[mode]]
    wtr = wte = 0; trs_s = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in tr[mode]]
    with torch.no_grad():
        for ids, typ, lab in te_s:
            y = LABEL0 + lab; a, b = write_seq(ids, typ); x = torch.tensor([a + [252] * (16 - len(a))]); t = torch.tensor([b + [0] * (16 - len(b))])
            wte += int(int(m.write_logits(x, t).argmax()) == y)
        for ids, typ, lab in trs_s:
            y = LABEL0 + lab; a, b = write_seq(ids, typ); x = torch.tensor([a + [252] * (16 - len(a))]); t = torch.tensor([b + [0] * (16 - len(b))])
            wtr += int(int(m.write_logits(x, t).argmax()) == y)
    print("seed", seed, "train", round(wtr / len(trs_s), 3), "test", round(wte / len(te_s), 3), flush=True)
