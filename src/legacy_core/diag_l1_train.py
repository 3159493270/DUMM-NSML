# -*- coding: utf-8 -*-
"""诊断 L1 训练 loss 不降：CPU vs DirectML，20 步，打印 mask/loss/梯度范数。"""
import json, os, sys, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import asst_school_L1 as L1

entries = L1.load_train(); vocab = json.load(open(L1.OUT_V, encoding="utf-8"))["vocab"]; V = len(vocab)
print("V", V, "mask_sum sample", end=" ", flush=True)
X, Y, M = L1.collate(vocab, [entries[0], entries[26], entries[-1]])
print(float(M.sum()), "len", X.shape, "ans_tokens", [int(y) for y in Y[0][M[0] > 0][:8]], flush=True)
for name, device in [("cpu", torch.device("cpu"))] + ([("dml", __import__("torch_directml").device())] if True else []):
    try:
        torch.manual_seed(0); m = L1.SchoolL1GPT(V).to(device); opt = torch.optim.Adam(m.parameters(), lr=5e-4)
        import random; rng = random.Random(0)
        for step in range(20):
            batch = [rng.choice(entries) for _ in range(8)]
            X, Y, M = L1.collate(vocab, batch); X = X.to(device); Y = Y.to(device); M = M.to(device)
            logits = m(X); loss = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), reduction="none")
            loss = (loss * M.reshape(-1)).sum() / M.sum()
            opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if step in (0, 1, 5, 10, 19):
                print(name, step, "loss", round(float(loss.detach().cpu()), 4), "gn", round(float(gn), 3), "Msum", float(M.sum()), flush=True)
    except Exception as ex:
        print(name, "ERR", repr(ex), flush=True)
