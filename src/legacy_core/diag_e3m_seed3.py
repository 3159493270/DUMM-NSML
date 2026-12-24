# -*- coding: utf-8 -*-
"""诊断 E3m 崩溃 seed3：看更长步数/loss 是否学习（不是预注册实验）。"""
import os, sys, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v51_e3l_mixed12 import get_protos, batch

torch.manual_seed(3); P = get_protos(); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(13)
for step in range(2500):
    X, T, Y, pos = batch(P, 32, g, "full")
    loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if step % 250 == 0 or step == 2499:
        m.eval(); tg = torch.Generator().manual_seed(999)
        with torch.no_grad():
            Xt, Tt, Yt, pt = batch(P, 256, tg, "full"); acc = float((m(Xt, Tt)[torch.arange(len(Xt)), pt].argmax(-1) == Yt).float().mean())
        m.train()
        print(step, "loss", round(float(loss), 3), "acc", round(acc, 3), flush=True)
