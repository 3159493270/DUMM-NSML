# -*- coding: utf-8 -*-
"""E5p：含 2 字符噪声 query 的记忆检索（64 字符 memory，硬指针）。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v72_e5p_results.json")
MEM, QUERY = 75, 76; MLEN = 64; QLEN = 16; V = 128; D = 64


class SoftMatchPointer64(nn.Module):
    def __init__(self):
        super().__init__(); self.E = torch.nn.Embedding(V, D)
    def forward(self, ids):
        mem = ids[:, 1:1 + MLEN]; q = ids[:, 1 + MLEN + 1:1 + MLEN + 1 + QLEN]
        Q = F.normalize(self.E(q), dim=-1); M = F.normalize(self.E(mem), dim=-1)
        S = torch.einsum("bid,bjd->bij", Q, M)
        scores = [torch.diagonal(S[:, :, p:p + QLEN], dim1=1, dim2=2).mean(-1) for p in range(MLEN - QLEN)]
        att = torch.stack(scores, dim=1).softmax(-1)
        pos = torch.arange(QLEN, MLEN); oh = F.one_hot(mem[:, pos], num_classes=V).float()
        return torch.einsum("bp,bpv->bv", att, oh), att


def make_ep(arr, s, variant, gen, noise=2):
    mem = arr[s:s + MLEN]
    p = int(torch.randint(0, MLEN - QLEN, (1,), generator=gen))
    q = list(mem[p:p + QLEN]); y = mem[p + QLEN]
    if variant in ("noisy", "corrupt"):
        js = torch.randperm(QLEN, generator=gen)[:noise].tolist()
        for j in js: q[j] = int(torch.randint(0, 75, (1,), generator=gen))
    if variant == "corrupt":
        s2 = int(torch.randint(0, max(1, len(arr) - MLEN), (1,), generator=gen)); mem = arr[s2:s2 + MLEN]
    return [MEM] + mem + [QUERY] + q, y


def train(seed):
    torch.manual_seed(seed); arr = load_arr(); split = int(len(arr) * 0.8)
    starts = list(range(0, split - MLEN, 8))
    m = SoftMatchPointer64(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(2000):
        xs, ys = [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, y = make_ep(arr, s, "noisy", g, 2); xs.append(a); ys.append(y)
        logits, att = m(torch.tensor(xs)); loss = F.cross_entropy(logits, torch.tensor(ys))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m, arr, split


def ev(m, arr, split, variant, seed=999):
    vs = list(range(split, len(arr) - MLEN, 64)); tg = torch.Generator().manual_seed(seed); ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            s = vs[int(torch.randint(0, len(vs), (1,), generator=tg))]
            a, y = make_ep(arr, s, variant, tg, 2); logits, att = m(torch.tensor([a]))
            phat = int(att[0].argmax()); mem = a[1:1 + MLEN]; pred = int(mem[phat + QLEN])
            ok += int(pred == int(y)); n += 1
    return ok / n


def main():
    res = {"note": "E5p 2-char-noise query memory retrieval 64-char hard pointer; not AGI", "runs": {}}
    for variant in ("noisy", "exact", "corrupt"):
        accs = []
        for s in (0, 1, 2):
            m, arr, split = train(s); accs.append(round(ev(m, arr, split, variant, 999 + s), 3))
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    n = res["runs"]["noisy"]["mean"]; e = res["runs"]["exact"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(n >= 0.70 and e >= 0.80 and c <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
