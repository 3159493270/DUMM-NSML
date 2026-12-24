# -*- coding: utf-8 -*-
"""诊断 E3j：共享主干在文本/图像/音频单模态 3 类任务上是否稳定，定位 9 类混合失败点。"""
import os, sys, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v43b_e3a_fixed_corrupt import get_protos

LR = 240; WRITE = 250; QUERY = 251; MW, MK, MV, MQ = 4, 5, 6, 7


def batch_for(P, n, gen):
    xs, ts, ys = [], [], []
    C = len(P)
    for _ in range(n):
        mapping = torch.randperm(C, generator=gen).tolist(); c = int(torch.randint(0, C, (1,), generator=gen))
        ids = [WRITE]; ty = [MW]
        for j, (p, pt) in enumerate(P):
            ids += list(p); ty += [MK] * len(p); ids.append(LR + mapping[j]); ty.append(MV)
        ids += [QUERY] + list(P[c][0]); ty += [MQ] + [MQ] * len(P[c][0])
        xs.append(ids); ts.append(ty); ys.append(LR + mapping[c])
    L = max(len(a) for a in xs); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])


P = get_protos()
subsets = {"text": P[:3], "image": P[3:6], "audio": P[6:9], "mixed9": P}
for name, PP in subsets.items():
    accs = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 10)
        for _ in range(1200):
            X, T, Y, pos = batch_for(PP, 32, g)
            loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval(); tg = torch.Generator().manual_seed(999)
        with torch.no_grad():
            X, T, Y, pos = batch_for(PP, 256, tg); pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
            accs.append(round(float((pred == Y).float().mean()), 3))
    print(name, accs, "mean", round(sum(accs) / 3, 3), flush=True)
