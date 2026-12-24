# -*- coding: utf-8 -*-
"""诊断 E5c：full 训练 2000 步看是否只是 500 步 undertraining（非预注册）。"""
import os, sys, time, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from l1_char_lm import L1CharGPT
from v60_l1_text_memory_random import load_arr, make_ep

torch.manual_seed(0); arr = load_arr(); split = int(len(arr) * 0.8)
train_starts = list(range(0, split - 64, 8)); val_starts = list(range(split, len(arr) - 64, 64))
try:
    import torch_directml
    device = torch_directml.device()
except Exception:
    device = torch.device("cpu")
m = L1CharGPT().to(device); opt = torch.optim.Adam(m.parameters(), lr=1e-4); g = torch.Generator().manual_seed(1)
t0 = time.perf_counter()
for step in range(2000):
    xs, ys = [], []
    for _ in range(16):
        s = train_starts[int(torch.randint(0, len(train_starts), (1,), generator=g))]
        a, y = make_ep(arr, s, "full", g); xs.append(a); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((len(xs), L), 0, dtype=torch.long)
    for i, a in enumerate(xs): X[i, :len(a)] = torch.tensor(a)
    logits = m(X.to(device))[torch.arange(len(X)), torch.tensor([L - 1] * len(X))]
    loss = F.cross_entropy(logits, torch.tensor(ys).to(device))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 250 == 0 or step == 1999:
        m.eval(); tg = torch.Generator().manual_seed(999); ok = n = 0
        with torch.no_grad():
            for _ in range(64):
                s = val_starts[int(torch.randint(0, len(val_starts), (1,), generator=tg))]
                a, y = make_ep(arr, s, "full", tg); Xv = torch.tensor([a]).to(device)
                pred = m(Xv)[0, len(a) - 1, :].argmax(-1); ok += int(int(pred) == int(y)); n += 1
        m.train()
        print(step, "loss", round(float(loss), 3), "val", round(ok / n, 3), "elapsed", round(time.perf_counter() - t0, 1), flush=True)
