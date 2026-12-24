# -*- coding: utf-8 -*-
"""诊断进度：3 类图像，三阶段回放，每个阶段后 evaluate A/B/C。"""
import os, sys, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v35_dynamic_weight import TinyGPT, load_data, seq_for, eval_acc, MAPS

tr, te = load_data()
trains = [(ids, typ, lab) for ids, typ, lab in tr["image"]]
tests = {"image": [(ids, typ, lab) for ids, typ, lab in te["image"]], "audio": []}


def batch(n, gen, phase):
    xs, ts, ys = [], [], []
    for _ in range(n):
        ids, typ, lab = trains[int(torch.randint(0, len(trains), (1,), generator=gen))]
        a, b = seq_for(ids, typ); xs.append(a); ts.append(b); ys.append(MAPS[phase][lab])
    L = max(len(a) for a in xs); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])


torch.manual_seed(0); m = TinyGPT(use_lora=False); params = list(m.parameters())
opt = torch.optim.Adam(params, lr=0.001); g = torch.Generator().manual_seed(1); rg = torch.Generator().manual_seed(2)
for pi, phase in enumerate(("A", "B", "C")):
    for step in range(1000):
        X, T, Y, pos = batch(32, g, phase)
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        for prev in ("A", "B", "C")[:pi]:
            Xr, Tr, Yr, pr = batch(32, rg, prev)
            loss = loss + F.cross_entropy(m(Xr, Tr)[torch.arange(len(Xr)), pr], Yr)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    print("after", phase, {ph: round(eval_acc(m, tests, ph), 3) for ph in ("A", "B", "C")}, flush=True)
