# -*- coding: utf-8 -*-
"""E5n：128 字符记忆 + soft-match pointer + 无位置监督 + 硬 argmax。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v70_e5n_results.json")
MEM, QUERY = 75, 76; MLEN = 128; QLEN = 16; V = 128; D = 64


class SoftMatchPointer128(nn.Module):
    def __init__(self):
        super().__init__(); self.E = nn.Embedding(V, D)
    def forward(self, ids):
        mem = ids[:, 1:1 + MLEN]; q = ids[:, 1 + MLEN + 1:1 + MLEN + 1 + QLEN]
        Q = F.normalize(self.E(q), dim=-1); M = F.normalize(self.E(mem), dim=-1)
        S = torch.einsum("bid,bjd->bij", Q, M)
        scores = [torch.diagonal(S[:, :, p:p + QLEN], dim1=1, dim2=2).mean(-1) for p in range(MLEN - QLEN)]
        att = torch.stack(scores, dim=1).softmax(-1)
        pos = torch.arange(QLEN, MLEN)
        oh = F.one_hot(mem[:, pos], num_classes=V).float()
        return torch.einsum("bp,bpv->bv", att, oh), att


def make_ep(arr, s, variant, gen):
    mem = arr[s:s + MLEN]
    p = int(torch.randint(0, MLEN - QLEN, (1,), generator=gen))
    q = mem[p:p + QLEN]; y = mem[p + QLEN]
    if variant == "corrupt":
        s2 = int(torch.randint(0, max(1, len(arr) - MLEN), (1,), generator=gen)); mem = arr[s2:s2 + MLEN]
    return [MEM] + mem + [QUERY] + q, y


def train(seed):
    torch.manual_seed(seed); arr = load_arr(); split = int(len(arr) * 0.8)
    starts = list(range(0, split - MLEN, 8))
    m = SoftMatchPointer128(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(2000):
        xs, ys = [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, y = make_ep(arr, s, "full", g); xs.append(a); ys.append(y)
        logits, att = m(torch.tensor(xs)); loss = F.cross_entropy(logits, torch.tensor(ys))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m, arr, split


def eval_acc(m, arr, split, variant, seed=999):
    vstarts = list(range(split, len(arr) - MLEN, 64)); tg = torch.Generator().manual_seed(seed); ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
            a, y = make_ep(arr, s, variant, tg); logits, att = m(torch.tensor([a]))
            phat = int(att[0].argmax()); mem = a[1:1 + MLEN]; pred = int(mem[phat + QLEN])
            ok += int(pred == int(y)); n += 1
    return ok / n


def main():
    res = {"note": "E5n 128-char memory hard argmax pointer no location sup; not AGI", "runs": {}}
    full_accs, cor_accs = [], []
    for s in (0, 1, 2):
        m, arr, split = train(s)
        f = eval_acc(m, arr, split, "full", 999 + s); c = eval_acc(m, arr, split, "corrupt", 1999 + s)
        full_accs.append(round(f, 3)); cor_accs.append(round(c, 3)); print(s, f, c, flush=True)
    res["runs"]["full"] = {"accs": full_accs, "mean": round(sum(full_accs) / 3, 3)}
    res["runs"]["corrupt"] = {"accs": cor_accs, "mean": round(sum(cor_accs) / 3, 3)}
    res["passed_prereg"] = bool(res["runs"]["full"]["mean"] >= 0.80 and res["runs"]["corrupt"]["mean"] <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
