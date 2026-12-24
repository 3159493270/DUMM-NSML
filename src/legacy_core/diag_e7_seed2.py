# -*- coding: utf-8 -*-
"""诊断 E7 seed2：2500 步崩在 .516，拉长到 5000 步看是否 undertraining。"""
import os, sys, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v90_e7_video_mixed import get_protos, batch
from v34_minimal_unified_prototype import UnifiedTokenGPT

torch.manual_seed(2); P = get_protos(); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(12)
for step in range(5000):
    X, T, Y, pos = batch(P, 32, g, "full")
    loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if step % 500 == 0 or step == 4999:
        m.eval()
        with torch.no_grad():
            tg = torch.Generator().manual_seed(999); Xt, Tt, Yt, pt = batch(P, 128, tg, "full")
            acc = float((m(Xt, Tt)[torch.arange(len(Xt)), pt].argmax(-1) == Yt).float().mean())
        m.train(); print(step, "loss", round(float(loss), 3), "full", round(acc, 3), flush=True)
