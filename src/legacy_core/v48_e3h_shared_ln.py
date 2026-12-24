# -*- coding: utf-8 -*-
"""E3h：共享主干输入 LayerNorm，同条件对照 adapter。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v43b_e3a_fixed_corrupt import get_protos, batch
from v34_minimal_unified_prototype import UnifiedTokenGPT

OUT = os.path.join(HERE, "v48_e3h_results.json")
D = 64


class SharedLNGPT(UnifiedTokenGPT):
    def __init__(self):
        super().__init__(); self.ln_in = nn.LayerNorm(D)
    def forward(self, ids, types):
        B, L = ids.shape
        h = self.tok(ids) + self.typ(types) + self.pos(torch.arange(L))[None]
        h = self.ln_in(h)
        mask = torch.triu(torch.full((L, L), -1e9), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        return self.head(h)


def run(seed):
    torch.manual_seed(seed); P = get_protos(); m = SharedLNGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.0005)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(1500):
        X, T, Y, pos = batch(P, 32, g, "full")
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999)
    with torch.no_grad():
        X, T, Y, pos = batch(P, 256, tg, "full"); pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
    return float((pred == Y).float().mean())


def main():
    res = {"note": "E3h shared input LayerNorm vs adapter .822; same seeds 6/7/8; not AGI", "adapter_e3g_mean": 0.822}
    accs = [round(run(s), 3) for s in (6, 7, 8)]
    res["runs"] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
    res["passed_prereg"] = bool(res["runs"]["mean"] >= 0.75 and res["runs"]["mean"] >= 0.822 - 0.05 and min(accs) >= 0.70)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
