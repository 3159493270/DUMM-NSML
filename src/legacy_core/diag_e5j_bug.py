# -*- coding: utf-8 -*-
"""诊断 E5j：att_argmax 与 target 是否一致，为什么 full 只有 .6。"""
import os, sys, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v66_e5j_supervised_pointer import SoftMatchPointer, make_ep
from v60_l1_text_memory_random import load_arr

torch.manual_seed(0); arr = load_arr(); split = int(len(arr) * 0.8)
starts = list(range(0, split - 32, 8)); vstarts = list(range(split, len(arr) - 32, 64))
m = SoftMatchPointer(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(1)
for _ in range(200):
    xs, ys, ps = [], [], []
    for _ in range(16):
        s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
        a, y, p = make_ep(arr, s, "full", g); xs.append(a); ys.append(y); ps.append(p)
    logits, att = m(torch.tensor(xs))
    loss = F.cross_entropy(logits, torch.tensor(ys)) + F.cross_entropy(torch.log(att.clamp_min(1e-8)), torch.tensor(ps))
    opt.zero_grad(); loss.backward(); opt.step()
m.eval(); tg = torch.Generator().manual_seed(999)
with torch.no_grad():
    for k in range(10):
        s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
        a, y, p = make_ep(arr, s, "full", tg)
        logits, att = m(torch.tensor([a]))
        print("p", p, "att_argmax", int(att[0].argmax()), "y", y, "logit_argmax", int(logits[0].argmax()),
              "att_top", round(float(att[0].max()), 2))
