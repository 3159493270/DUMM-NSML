# -*- coding: utf-8 -*-
"""诊断 E3e：SharedMLPGPT 为何停在 chance；打印 loss/参数梯度。"""
import os, sys, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v45_e3e_shared_mlp import SharedMLPGPT
from v43b_e3a_fixed_corrupt import get_protos, batch

torch.manual_seed(0); P = get_protos(); m = SharedMLPGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator(); g.manual_seed(0)
print("params", sum(p.numel() for p in m.parameters()), flush=True)
for step in range(300):
    X, T, Y, pos = batch(P, 32, g, "full")
    loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0 or step == 299:
        with torch.no_grad():
            tg = torch.Generator(); tg.manual_seed(999); Xt, Tt, Yt, pt = batch(P, 64, tg, "full")
            acc = float((m(Xt, Tt)[torch.arange(len(Xt)), pt].argmax(-1) == Yt).float().mean())
        print(step, "loss", round(float(loss), 3), "acc", round(acc, 3), "proj_grad", None if m.proj[0].weight.grad is None else round(float(m.proj[0].weight.grad.norm()), 4), flush=True)
