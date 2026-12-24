# -*- coding: utf-8 -*-
"""E5ae：词级 token 的跨语料 pointer 记忆检索（训练 book，测试 Tutorial）。"""
import json, os, re, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)

OUT = os.path.join(HERE, "v87_e5ae_results.json")
MLEN = 64; QLEN = 16; D = 64; T = 20.0


def words(txt):
    return re.findall(r"[A-Za-z]+", txt.lower())


def load():
    book = open(os.path.join(ROOT, "book_analects.txt"), encoding="utf-8").read()
    a = book.find("*** START OF"); b = book.find("*** END OF")
    body = book[(a if a >= 0 else 0):(b if b > a else len(book))]
    doc = open(os.path.join(os.path.dirname(ROOT), "ace-step", "ACE-Step-1.5-main", "docs", "en", "Tutorial.md"), encoding="utf-8").read()
    wb, wd = words(body), words(doc)
    vocab = sorted(set(wb) | set(wd)); stoi = {w: i for i, w in enumerate(vocab)}
    C = len(vocab); MEM = C; QUERY = C + 1; V = C + 2
    return [stoi[w] for w in wb], [stoi[w] for w in wd], V, MEM, QUERY


class Pointer(nn.Module):
    def __init__(self, V):
        super().__init__(); self.V = V; self.E = nn.Embedding(V, D)
    def forward(self, ids, temp=1.0):
        mem = ids[:, 1:1 + MLEN]; q = ids[:, 1 + MLEN + 1:1 + MLEN + 1 + QLEN]
        Q = F.normalize(self.E(q), dim=-1); M = F.normalize(self.E(mem), dim=-1)
        S = torch.einsum("bid,bjd->bij", Q, M)
        scores = [torch.diagonal(S[:, :, p:p + QLEN], dim1=1, dim2=2).mean(-1) for p in range(MLEN - QLEN)]
        att = (torch.stack(scores, dim=1) * temp).softmax(-1)
        pos = torch.arange(QLEN, MLEN); oh = F.one_hot(mem[:, pos], num_classes=self.V).float()
        return torch.einsum("bp,bpv->bv", att, oh), att


def make_ep(arr, s, MEM, QUERY, variant, gen):
    mem = arr[s:s + MLEN]
    p = int(torch.randint(0, MLEN - QLEN, (1,), generator=gen))
    q = mem[p:p + QLEN]; y = mem[p + QLEN]
    if variant == "corrupt":
        s2 = int(torch.randint(0, max(1, len(arr) - MLEN), (1,), generator=gen)); mem = arr[s2:s2 + MLEN]
    return [MEM] + mem + [QUERY] + q, y


def train(seed, book, V, MEM, QUERY):
    torch.manual_seed(seed); split = int(len(book) * 0.8); starts = list(range(0, split - MLEN, 8))
    m = Pointer(V); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(2000):
        xs, ys = [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, y = make_ep(book, s, MEM, QUERY, "full", g); xs.append(a); ys.append(y)
        logits, att = m(torch.tensor(xs)); loss = F.cross_entropy(logits, torch.tensor(ys))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m


def ev(m, doc, V, MEM, QUERY, variant, seed=999):
    starts = list(range(0, max(1, len(doc) - MLEN), 64)); tg = torch.Generator().manual_seed(seed); ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=tg))]
            a, y = make_ep(doc, s, MEM, QUERY, variant, tg); logits, att = m(torch.tensor([a]), temp=T)
            ok += int(int(logits[0].argmax()) == int(y)); n += 1
    return ok / n


def main():
    book, doc, V, MEM, QUERY = load()
    res = {"note": "E5ae word-level cross-corpus pointer; train book, test Tutorial; not AGI", "vocab": V, "runs": {}}
    for variant in ("full", "corrupt"):
        accs = []
        for s in (0, 1, 2):
            m = train(s, book, V, MEM, QUERY); accs.append(round(ev(m, doc, V, MEM, QUERY, variant, 999 + s), 3))
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.70 and c <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
