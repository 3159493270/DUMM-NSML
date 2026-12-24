# -*- coding: utf-8 -*-
"""诊断 E5j：位置辅助损失权重 5.0（seed0）是否改善 pointer 定位。"""
import os, sys, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v66_e5j_supervised_pointer import SoftMatchPointer, make_ep
from v60_l1_text_memory_random import load_arr

torch.manual_seed(0); arr = load_arr(); split = int(len(arr) * 0.8)
starts = list(range(0, split - 32, 8)); vstarts = list(range(split, len(arr) - 32, 64))
m = SoftMatchPointer(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(1)
for step in range(1000):
    xs, ys, ps = [], [], []
    for _ in range(16):
        s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
        a, y, p = make_ep(arr, s, "full", g); xs.append(a); ys.append(y); ps.append(p)
    logits, att = m(torch.tensor(xs))
    loss_main = F.cross_entropy(logits, torch.tensor(ys))
    loss_aux = F.cross_entropy(torch.log(att.clamp_min(1e-8)), torch.tensor(ps))
    loss = loss_main + 5.0 * loss_aux
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 200 == 0 or step == 999:
        m.eval(); tg = torch.Generator().manual_seed(999); ok = n = aok = 0
        with torch.no_grad():
            for _ in range(256):
                s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
                a, y, p = make_ep(arr, s, "full", tg); logits, att = m(torch.tensor([a]))
                ok += int(int(logits[0].argmax()) == int(y)); aok += int(int(att[0].argmax()) == int(p)); n += 1
        m.train()
        print(step, "loss", round(float(loss), 3), "full", round(ok / n, 3), "att_acc", round(aok / n, 3), flush=True)
