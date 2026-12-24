# -*- coding: utf-8 -*-
"""E3f：共享输入 MLP 残差+LayerNorm 修复（参数匹配 E3d adapter）。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v43b_e3a_fixed_corrupt import get_protos, batch

OUT = os.path.join(HERE, "v46_e3f_results.json")
D = 64


class SharedResMLPGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(256, D); self.typ = nn.Embedding(9, D); self.pos = nn.Embedding(128, D)
        self.proj = nn.Sequential(nn.Linear(D, 96), nn.GELU(), nn.Linear(96, D))
        self.ln_in = nn.LayerNorm(D)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=D, nhead=4, dim_feedforward=128,
                                                               dropout=0.0, batch_first=True, activation="gelu") for _ in range(2)])
        self.head = nn.Linear(D, 256)
    def forward(self, ids, types):
        B, L = ids.shape
        e = self.tok(ids)
        h = self.ln_in(e + self.proj(e)) + self.typ(types) + self.pos(torch.arange(L))[None]
        mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        return self.head(h)


def run(seed):
    torch.manual_seed(seed); P = get_protos(); m = SharedResMLPGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(1200):
        X, T, Y, pos = batch(P, 32, g, "full")
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(seed + 999)
    with torch.no_grad():
        X, T, Y, pos = batch(P, 256, tg, "full"); pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
    return float((pred == Y).float().mean())


def main():
    res = {"note": "E3f shared residual MLP+LN vs E3d adapter; not AGI", "adapter_e3d_mean": 0.897, "shared_e3b_mean": 0.783}
    accs = [round(run(s), 3) for s in (0, 1, 2)]
    res["runs"] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
    res["passed_prereg"] = bool(res["runs"]["mean"] >= 0.75 and res["runs"]["mean"] >= res["adapter_e3d_mean"] - 0.05)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
