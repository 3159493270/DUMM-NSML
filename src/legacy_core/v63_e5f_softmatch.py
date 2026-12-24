# -*- coding: utf-8 -*-
"""E5f：可微软子串匹配 pointer，真实文本随机位置记忆检索。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v63_e5f_results.json")
MEM, QUERY = 75, 76; MLEN = 32; QLEN = 16; V = 128; D = 32


class SoftMatchPointer(nn.Module):
    def __init__(self):
        super().__init__(); self.E = nn.Embedding(V, D)
    def forward(self, ids):
        # ids: [MEM] + mem32 + [QUERY] + q16
        mem = ids[:, 1:1 + MLEN]; q = ids[:, 1 + MLEN + 1:1 + MLEN + 1 + QLEN]
        Q = F.normalize(self.E(q), dim=-1); M = F.normalize(self.E(mem), dim=-1)
        S = torch.einsum("bid,bjd->bij", Q, M)  # B, QLEN, MLEN
        scores = []
        for p in range(0, MLEN - QLEN):
            scores.append(torch.diagonal(S[:, :, p:p + QLEN], dim1=1, dim2=2).mean(-1))
        att = torch.stack(scores, dim=1).softmax(-1)  # B, starts (0..15)
        # target char = memory[p + QLEN]
        pos = torch.arange(QLEN, MLEN)  # 16..31
        target_ids = mem[:, pos]  # B, starts
        oh = F.one_hot(target_ids, num_classes=V).float()  # B,starts,V
        logits = torch.einsum("bp,bpv->bv", att, oh)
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
    m = SoftMatchPointer(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(1000):
        xs, ys = [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, y = make_ep(arr, s, variant, g); xs.append(a); ys.append(y)
        X = torch.tensor(xs); logits, _ = m(X)
        loss = F.cross_entropy(logits, torch.tensor(ys))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999); ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
            a, y = make_ep(arr, s, variant, tg)
            logits, _ = m(torch.tensor([a]))
            ok += int(int(logits[0].argmax()) == int(y)); n += 1
    return ok / n


def main():
    res = {"note": "E5f differentiable soft-substring-match pointer real text; not E3/AGI", "runs": {}}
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
