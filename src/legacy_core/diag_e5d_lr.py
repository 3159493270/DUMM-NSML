# -*- coding: utf-8 -*-
"""诊断 E5d：提高 lr 到 3e-4、1000 步，seed0，看随机位置检索是否可学。"""
import os, sys, time, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from l1_char_lm import L1CharGPT
from v61_e5d_short_memory import make_ep, load_arr

torch.manual_seed(0); arr = load_arr(); split = int(len(arr) * 0.8)
starts = list(range(0, split - 32, 8)); vstarts = list(range(split, len(arr) - 32, 64))
try:
    import torch_directml
    device = torch_directml.device()
except Exception:
    device = torch.device("cpu")
m = L1CharGPT().to(device); opt = torch.optim.Adam(m.parameters(), lr=3e-4); g = torch.Generator().manual_seed(1)
t0 = time.perf_counter()
for step in range(1000):
    xs, ys = [], []
    for _ in range(16):
        s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
        a, y = make_ep(arr, s, "full", g); xs.append(a); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((len(xs), L), 0, dtype=torch.long)
    for i, a in enumerate(xs): X[i, :len(a)] = torch.tensor(a)
    loss = F.cross_entropy(m(X.to(device))[torch.arange(len(X)), torch.tensor([L - 1] * len(X))], torch.tensor(ys).to(device))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 200 == 0 or step == 999:
        m.eval(); tg = torch.Generator().manual_seed(999); ok = n = 0
        with torch.no_grad():
            for _ in range(64):
                s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
                a, y = make_ep(arr, s, "full", tg); pred = m(torch.tensor([a]).to(device))[0, len(a) - 1, :].argmax(-1)
                ok += int(int(pred) == int(y)); n += 1
        m.train(); print(step, "loss", round(float(loss), 3), "val", round(ok / n, 3), "elapsed", round(time.perf_counter() - t0, 1), flush=True)
