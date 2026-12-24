# -*- coding: utf-8 -*-
"""E5s：统一序列 Transformer + pointer head + 硬 argmax 读出（真实文本随机位置）。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v75_e5s_results.json")
MEM, QUERY = 75, 76; MLEN = 32; QLEN = 16; V = 128; D = 64


class PointerUnified(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.pos = nn.Embedding(64, D)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=D, nhead=4, dim_feedforward=128,
                                                               dropout=0.0, batch_first=True, activation="gelu") for _ in range(2)])
        self.qptr = nn.Linear(D, D); self.kptr = nn.Linear(D, D)
    def forward(self, ids):
        B, L = ids.shape; dev = ids.device
        h = self.tok(ids) + self.pos(torch.arange(L, device=dev))[None]
        mask = torch.triu(torch.full((L, L), -1e9, device=dev, dtype=torch.float32), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        q = self.qptr(h[:, -1, :]); k = self.kptr(h[:, 1:1 + MLEN, :])
        att = torch.einsum("bd,bmd->bm", q, k).softmax(-1)
        mem = ids[:, 1:1 + MLEN]
        oh = F.one_hot(mem, num_classes=V).float()
        logits = torch.einsum("bm,bmv->bv", att, oh)
        return logits, att


def make_ep(arr, s, variant, gen):
    mem = arr[s:s + MLEN]
    p = int(torch.randint(0, MLEN - QLEN, (1,), generator=gen))
    q = mem[p:p + QLEN]; y = mem[p + QLEN]
    if variant == "corrupt":
        s2 = int(torch.randint(0, max(1, len(arr) - MLEN), (1,), generator=gen)); mem = arr[s2:s2 + MLEN]
    return [MEM] + mem + [QUERY] + q, y


def run(variant, seed):
    torch.manual_seed(seed); arr = load_arr(); split = int(len(arr) * 0.8)
    starts = list(range(0, split - MLEN, 8)); vstarts = list(range(split, len(arr) - MLEN, 64))
    m = PointerUnified(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(1500):
        xs, ys = [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, y = make_ep(arr, s, "full", g); xs.append(a); ys.append(y)
        logits, att = m(torch.tensor(xs)); loss = F.cross_entropy(logits, torch.tensor(ys))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999); ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
            a, y = make_ep(arr, s, variant, tg); logits, att = m(torch.tensor([a]))
            mem = a[1:1 + MLEN]; phat = int(att[0].argmax()); pred = int(mem[phat])
            ok += int(pred == int(y)); n += 1
    return ok / n


def main():
    res = {"note": "E5s unified-sequence transformer pointer hard argmax; no location sup; not AGI", "runs": {}}
    for variant in ("full", "corrupt"):
        accs = [round(run(variant, s), 3) for s in (0, 1, 2)]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.80 and c <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
