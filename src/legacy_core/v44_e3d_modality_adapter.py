# -*- coding: utf-8 -*-
"""E3d：模态专属 adapter 对照（共享主干，输入 embedding 过每模态 Linear）。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v43b_e3a_fixed_corrupt import get_protos, make_ep, batch
from v34_minimal_unified_prototype import UnifiedTokenGPT

OUT = os.path.join(HERE, "v44_e3d_results.json")
D = 64


class AdapterGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(256, D); self.typ = nn.Embedding(9, D); self.pos = nn.Embedding(128, D)
        # 模态专属 adapter：text(1), image(2), audio(3)
        self.adapters = nn.ModuleDict({str(t): nn.Linear(D, D) for t in (1, 2, 3)})
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=D, nhead=4, dim_feedforward=128,
                                                               dropout=0.0, batch_first=True, activation="gelu") for _ in range(2)])
        self.head = nn.Linear(D, 256)
    def forward(self, ids, types):
        B, L = ids.shape
        e = self.tok(ids)
        out = e.clone()
        for k, ad in self.adapters.items():
            m = types == int(k)
            if m.any(): out[m] = ad(e[m])
        h = out + self.typ(types) + self.pos(torch.arange(L))[None]
        mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        return self.head(h)


def run(seed):
    torch.manual_seed(seed); P = get_protos(); m = AdapterGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(1200):
        X, T, Y, pos = batch(P, 32, g, "full")
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(seed + 999)
    with torch.no_grad():
        X, T, Y, pos = batch(P, 256, tg, "full")
        pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
    return float((pred == Y).float().mean())


def main():
    res = {"note": "E3d modality-specific adapter baseline; shared full from E3b seeds0/1/2; not AGI", "adapter": {}, "shared_full_e3b_mean": 0.783, "oracle_rag_upper_bound": 1.0}
    accs = [round(run(s), 3) for s in (0, 1, 2)]
    res["adapter"] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
    res["shared_not_worse_than_adaptor_005"] = bool(0.783 >= res["adapter"]["mean"] - 0.05)
    res["passed_prereg"] = bool(0.783 >= 0.75 and res["adapter"]["mean"] <= 0.783 + 0.05 and res["shared_not_worse_than_adaptor_005"])
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
