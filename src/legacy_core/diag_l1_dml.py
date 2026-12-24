# -*- coding: utf-8 -*-
"""诊断 DML 训练 loss 不降：标准 CE vs masked weighted vs 选位置 CE；并打印梯度绝对值。"""
import json, os, random, sys, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import asst_school_L1 as L1

entries = L1.load_train(); vocab = json.load(open(L1.OUT_V, encoding="utf-8"))["vocab"]; V = len(vocab)
try:
    import torch_directml
    dml = torch_directml.device()
except Exception as e:
    dml = torch.device("cpu"); print("no dml", e)


def grads(m):
    s = 0.0
    for p in m.parameters():
        if p.grad is not None: s += float(p.grad.detach().abs().sum().cpu())
    return s


for name, dev, mode in [("dml_std", dml, "std"), ("dml_weighted", dml, "weighted"), ("dml_select", dml, "select"), ("cpu_weighted", torch.device("cpu"), "weighted")]:
    torch.manual_seed(0); rng = random.Random(0); m = L1.SchoolL1GPT(V).to(dev); opt = torch.optim.Adam(m.parameters(), lr=5e-4)
    for step in range(10):
        batch = [rng.choice(entries) for _ in range(8)]
        X, Y, M = L1.collate(vocab, batch); X = X.to(dev); Y = Y.to(dev); M = M.to(dev)
        logits = m(X)
        if mode == "std":
            loss = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1))
        elif mode == "weighted":
            loss = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), reduction="none")
            loss = (loss * M.reshape(-1)).sum() / M.sum()
        else:
            sel = M.reshape(-1) > 0
            loss = F.cross_entropy(logits.reshape(-1, V)[sel], Y.reshape(-1)[sel])
        opt.zero_grad(); loss.backward()
        g = grads(m); opt.step()
        if step in (0, 1, 5, 9): print(name, step, "loss", round(float(loss.detach().cpu()), 4), "gradabs", round(g, 3), flush=True)
