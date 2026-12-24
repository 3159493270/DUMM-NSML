# -*- coding: utf-8 -*-
"""L1 上学速度基准：D300/6层/FF1200/V326/seq256/batch8，DirectML。"""
import time, torch, torch.nn as nn, torch.nn.functional as F

class M(nn.Module):
    def __init__(self, V=326, D=300, L=6, H=4, FF=1200, ML=512):
        super().__init__(); self.tok = nn.Embedding(V, D); self.pos = nn.Embedding(ML, D)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=D, nhead=H, dim_feedforward=FF, dropout=0.0, batch_first=True, activation="gelu") for _ in range(L)])
        self.head = nn.Linear(D, V)
    def forward(self, x):
        B, T = x.shape; dev = x.device
        h = self.tok(x) + self.pos(torch.arange(T, device=dev))[None]
        mask = torch.triu(torch.full((T, T), -1e9, device=dev, dtype=torch.float32), diagonal=1)
        for l in self.layers: h = l(h, src_mask=mask)
        return self.head(h)

try:
    import torch_directml
    dev = torch_directml.device()
except Exception as e:
    dev = torch.device("cpu"); print("no directml", e)
torch.manual_seed(0); m = M().to(dev); opt = torch.optim.Adam(m.parameters(), lr=5e-4)
x = torch.randint(0, 326, (8, 256), device=dev); y = torch.randint(0, 326, (8, 256), device=dev)
print("params", sum(p.numel() for p in m.parameters()), "dev", dev, flush=True)
t0 = time.perf_counter()
for i in range(5):
    loss = F.cross_entropy(m(x).reshape(-1, 326), y.reshape(-1)); opt.zero_grad(); loss.backward(); opt.step()
    print(i, round(time.perf_counter() - t0, 2), flush=True)
print("s_per_step", round((time.perf_counter() - t0) / 5, 3), flush=True)
