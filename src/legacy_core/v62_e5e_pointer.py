# -*- coding: utf-8 -*-
"""E5e：真实文本 memory + 显式 pointer/copy 读头（随机位置检索）。"""
import json, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v62_e5e_results.json")
MEM, QUERY = 75, 76; MLEN = 32; QLEN = 16; D = 64; V = 128


class PointerMemoryGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.pos = nn.Embedding(128, D)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=D, nhead=4, dim_feedforward=128,
                                                               dropout=0.0, batch_first=True, activation="gelu") for _ in range(2)])
        self.qptr = nn.Linear(D, D); self.kptr = nn.Linear(D, D)
    def forward(self, ids):
        B, L = ids.shape
        h = self.tok(ids) + self.pos(torch.arange(L))[None]
        mask = torch.triu(torch.full((L, L), -1e9, dtype=torch.float32), diagonal=1)
        for layer in self.layers: h = layer(h, src_mask=mask)
        q = self.qptr(h[:, -1, :])
        mem_h = h[:, :MLEN, :]
        k = self.kptr(mem_h)
        scores = torch.einsum("bd,bmd->bm", q, k) / (D ** 0.5)
        att = scores.softmax(-1)
        mem_ids = ids[:, :MLEN]
        onehot = F.one_hot(mem_ids, num_classes=V).float()
        return torch.einsum("bm,bmv->bv", att, onehot), att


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
    m = PointerMemoryGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(1200):
        xs, ys = [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, y = make_ep(arr, s, variant, g); xs.append(a); ys.append(y)
        L = max(len(a) for a in xs); X = torch.full((len(xs), L), 0, dtype=torch.long)
        for i, a in enumerate(xs): X[i, :len(a)] = torch.tensor(a)
        logits, _ = m(X)
        loss = F.cross_entropy(logits, torch.tensor(ys))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999); ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
            a, y = make_ep(arr, s, variant, tg); logits, _ = m(torch.tensor([a]))
            ok += int(int(logits[0].argmax()) == int(y)); n += 1
    return ok / n


def main():
    res = {"note": "E5e explicit pointer/copy read head real text random-offset; not full E3/AGI", "runs": {}}
    t0 = time.perf_counter()
    for variant in ("full", "corrupt"):
        accs = [round(run(variant, s), 3) for s in (0, 1, 2)]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.80 and c <= 0.30)
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"], "elapsed_s": res["elapsed_s"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
