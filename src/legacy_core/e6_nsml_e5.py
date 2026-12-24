# -*- coding: utf-8 -*-
"""E6：NSML JSONL 持久化 blocks → E5 pointer 读回（集成 smoke）。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from nsml_min import NSMLStore
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v89_e6_results.json")
MEM, QUERY = 75, 76; MLEN = 64; QLEN = 16; V = 128; D = 64; T = 20.0


class Pointer(nn.Module):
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


def train(seed, arr):
    torch.manual_seed(seed); split = int(len(arr) * 0.8); starts = list(range(0, split - MLEN, 8))
    m = Pointer(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(2000):
        xs, ys = [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            mem = arr[s:s + MLEN]; p = int(torch.randint(0, MLEN - QLEN, (1,), generator=g))
            xs.append([MEM] + mem + [QUERY] + mem[p:p + QLEN]); ys.append(mem[p + QLEN])
        logits, att = m(torch.tensor(xs), temp=1.0); loss = F.cross_entropy(logits, torch.tensor(ys))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m


def main():
    arr, _ = load_arr(), None
    store_path = os.path.join(HERE, "nsml_e5_store.jsonl")
    if os.path.exists(store_path): os.remove(store_path)
    s = NSMLStore(store_path)
    blocks = []
    starts = [int(i * (len(arr) - MLEN - 1) / 8) for i in range(8)]
    for i, st in enumerate(starts):
        toks = arr[st:st + MLEN]
        trust = [0.9, 0.4, 0.8, 0.7, 0.6, 0.55, 0.95, 0.65][i]
        s.write(f"mem_{i}", toks, trust=trust, source="book_analects")
        blocks.append((f"mem_{i}", toks, trust))
    s2 = NSMLStore(store_path); loaded = s2.load(); kept = s2.trust_filter(threshold=0.5)
    persist_ok = len(loaded) == 8 and [b["id"] for b in kept] == ["mem_0", "mem_2", "mem_3", "mem_4", "mem_5", "mem_6", "mem_7"]
    # 每个 reloaded block 随机 16 个偏移查询
    rng = torch.Generator().manual_seed(777)
    episodes = []
    for b in kept:
        mem = b["tokens"]
        for _ in range(16):
            p = int(torch.randint(0, MLEN - QLEN, (1,), generator=rng))
            episodes.append((mem, mem[p:p + QLEN], mem[p + QLEN]))
    res = {"note": "E6 NSML JSONL -> E5 pointer integration smoke; not production NSML/AGI",
           "persisted": persist_ok, "loaded": len(loaded), "kept": len(kept), "episodes": len(episodes), "runs": {}}
    for seed in (0, 1, 2):
        m = train(seed, arr); ok = n = 0
        with torch.no_grad():
            for mem, q, y in episodes:
                ids = torch.tensor([[MEM] + mem + [QUERY] + q]); logits, att = m(ids, temp=T)
                ok += int(int(logits[0].argmax()) == y); n += 1
        # corrupt：memory 换成另一条 reloaded block
        okc = nc = 0
        with torch.no_grad():
            for mem, q, y in episodes:
                other = kept[int(torch.randint(0, len(kept), (1,), generator=rng))]["tokens"]
                ids = torch.tensor([[MEM] + other + [QUERY] + q]); logits, att = m(ids, temp=T)
                okc += int(int(logits[0].argmax()) == y); nc += 1
        res["runs"][str(seed)] = {"full": round(ok / n, 3), "corrupt": round(okc / nc, 3)}
        print("seed", seed, res["runs"][str(seed)], flush=True)
    fm = sum(r["full"] for r in res["runs"].values()) / 3
    cm = sum(r["corrupt"] for r in res["runs"].values()) / 3
    res["full_mean"] = round(fm, 3); res["corrupt_mean"] = round(cm, 3)
    res["passed_prereg"] = bool(persist_ok and fm >= 0.80 and cm <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
