# -*- coding: utf-8 -*-
"""E5u：memory 局部字符破坏下的硬指针检索（64 字符 memory）。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v77_e5u_results.json")
MEM, QUERY = 75, 76; MLEN = 64; QLEN = 16; V = 128; D = 64


class Pointer64(nn.Module):
    def __init__(self):
        super().__init__(); self.E = nn.Embedding(V, D)
    def forward(self, ids):
        mem = ids[:, 1:1 + MLEN]; q = ids[:, 1 + MLEN + 1:1 + MLEN + 1 + QLEN]
        Q = F.normalize(self.E(q), dim=-1); M = F.normalize(self.E(mem), dim=-1)
        S = torch.einsum("bid,bjd->bij", Q, M)
        scores = [torch.diagonal(S[:, :, p:p + QLEN], dim1=1, dim2=2).mean(-1) for p in range(MLEN - QLEN)]
        att = torch.stack(scores, dim=1).softmax(-1)
        pos = torch.arange(QLEN, MLEN); oh = F.one_hot(mem[:, pos], num_classes=V).float()
        return torch.einsum("bp,bpv->bv", att, oh), att


def make_ep(arr, s, gen, corrupt_k=0):
    mem = list(arr[s:s + MLEN])
    p = int(torch.randint(0, MLEN - QLEN, (1,), generator=gen))
    q = mem[p:p + QLEN]; y = mem[p + QLEN]
    if corrupt_k > 0:
        ks = min(corrupt_k, MLEN)
        for j in torch.randperm(MLEN, generator=gen)[:ks].tolist():
            mem[j] = int(torch.randint(0, 75, (1,), generator=gen))
    return [MEM] + mem + [QUERY] + q, y


def train(seed):
    torch.manual_seed(seed); arr = load_arr(); split = int(len(arr) * 0.8); starts = list(range(0, split - MLEN, 8))
    m = Pointer64(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(2000):
        xs, ys = [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, y = make_ep(arr, s, g, 0); xs.append(a); ys.append(y)
        logits, att = m(torch.tensor(xs)); loss = F.cross_entropy(logits, torch.tensor(ys))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m, arr, split


def ev(m, arr, split, corrupt_k, seed=999):
    vs = list(range(split, len(arr) - MLEN, 64)); tg = torch.Generator().manual_seed(seed); ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            s = vs[int(torch.randint(0, len(vs), (1,), generator=tg))]
            a, y = make_ep(arr, s, tg, corrupt_k); logits, att = m(torch.tensor([a]))
            phat = int(att[0].argmax()); mem = a[1:1 + MLEN]; pred = int(mem[phat + QLEN])
            ok += int(pred == int(y)); n += 1
    return ok / n


def main():
    res = {"note": "E5u partial memory corruption hard pointer; 64-char memory; not AGI", "runs": {}}
    for k in (0, 8, 16, 64):
        accs = []
        for s in (0, 1, 2):
            m, arr, split = train(s); accs.append(round(ev(m, arr, split, k, 999 + s), 3))
        res["runs"][f"k{k}"] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(k, res["runs"][f"k{k}"], flush=True)
    r = res["runs"]
    res["passed_prereg"] = bool(r["k8"]["mean"] >= 0.80 and r["k16"]["mean"] >= 0.60 and r["k64"]["mean"] <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
