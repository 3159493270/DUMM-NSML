# -*- coding: utf-8 -*-
"""E5v：温度锐化软读出（T=20，不硬 argmax）替代硬指针。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v78_e5v_results.json")
MEM, QUERY = 75, 76; MLEN = 64; QLEN = 16; V = 128; D = 64; T = 20.0


class Pointer64Temp(nn.Module):
    def __init__(self):
        super().__init__(); self.E = nn.Embedding(V, D)
    def forward(self, ids, temp=1.0):
        mem = ids[:, 1:1 + MLEN]; q = ids[:, 1 + MLEN + 1:1 + MLEN + 1 + QLEN]
        Q = F.normalize(self.E(q), dim=-1); M = F.normalize(self.E(mem), dim=-1)
        S = torch.einsum("bid,bjd->bij", Q, M)
        scores = [torch.diagonal(S[:, :, p:p + QLEN], dim1=1, dim2=2).mean(-1) for p in range(MLEN - QLEN)]
        att = (torch.stack(scores, dim=1) * temp).softmax(-1)
        pos = torch.arange(QLEN, MLEN); oh = F.one_hot(mem[:, pos], num_classes=V).float()
        return torch.einsum("bp,bpv->bv", att, oh), att


def make_ep(arr, s, variant, gen):
    mem = arr[s:s + MLEN]
    p = int(torch.randint(0, MLEN - QLEN, (1,), generator=gen))
    q = mem[p:p + QLEN]; y = mem[p + QLEN]
    if variant == "corrupt":
        s2 = int(torch.randint(0, max(1, len(arr) - MLEN), (1,), generator=gen)); mem = arr[s2:s2 + MLEN]
    return [MEM] + mem + [QUERY] + q, y


def train(seed):
    torch.manual_seed(seed); arr = load_arr(); split = int(len(arr) * 0.8); starts = list(range(0, split - MLEN, 8))
    m = Pointer64Temp(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(2000):
        xs, ys = [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, y = make_ep(arr, s, "full", g); xs.append(a); ys.append(y)
        logits, att = m(torch.tensor(xs), temp=1.0); loss = F.cross_entropy(logits, torch.tensor(ys))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m, arr, split


def ev(m, arr, split, variant, seed=999):
    vs = list(range(split, len(arr) - MLEN, 64)); tg = torch.Generator().manual_seed(seed); ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            s = vs[int(torch.randint(0, len(vs), (1,), generator=tg))]
            a, y = make_ep(arr, s, variant, tg); logits, att = m(torch.tensor([a]), temp=T)
            ok += int(int(logits[0].argmax()) == int(y)); n += 1
    return ok / n


def main():
    res = {"note": "E5v soft readout with temperature T=20; 64-char memory; not AGI", "runs": {}}
    for variant in ("full", "corrupt"):
        accs = []
        for s in (0, 1, 2):
            m, arr, split = train(s); accs.append(round(ev(m, arr, split, variant, 999 + s), 3))
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.80 and c <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
