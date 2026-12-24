# -*- coding: utf-8 -*-
"""E5ab：训练 book_analects，测试 3 份 held-out 英文文档。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v82_e5z_cross_corpus import Pointer, MLEN, QLEN, T, D

OUT = os.path.join(HERE, "v84_e5ab_results.json")
DOCS = ["Tutorial.md", "API.md", "INSTALL.md"]


def load_texts():
    book = open(os.path.join(ROOT, "book_analects.txt"), encoding="utf-8").read()
    a = book.find("*** START OF"); b = book.find("*** END OF")
    body = book[(a if a >= 0 else 0):(b if b > a else len(book))].replace("\r\n", "\n")
    docs = {}
    for name in DOCS:
        docs[name] = open(os.path.join(os.path.dirname(ROOT), "ace-step", "ACE-Step-1.5-main", "docs", "en", name), encoding="utf-8").read()
    chars = sorted(set(body) | set("".join(docs.values())))
    stoi = {c: i for i, c in enumerate(chars)}
    C = len(chars); MEM = C; QUERY = C + 1; V = C + 2
    arr_book = [stoi.get(c, 0) for c in body]
    arr_docs = {k: [stoi.get(c, 0) for c in v] for k, v in docs.items()}
    return arr_book, arr_docs, V, MEM, QUERY


def make_ep(arr, s, MEM, QUERY, variant, gen):
    mem = arr[s:s + MLEN]
    p = int(torch.randint(0, MLEN - QLEN, (1,), generator=gen))
    q = mem[p:p + QLEN]; y = mem[p + QLEN]
    if variant == "corrupt":
        s2 = int(torch.randint(0, max(1, len(arr) - MLEN), (1,), generator=gen)); mem = arr[s2:s2 + MLEN]
    return [MEM] + mem + [QUERY] + q, y


def train(seed, book, V, MEM, QUERY):
    torch.manual_seed(seed); split = int(len(book) * 0.8); starts = list(range(0, split - MLEN, 8))
    m = Pointer(V, MEM, QUERY); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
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
    book, docs, V, MEM, QUERY = load_texts()
    res = {"note": "E5ab train book, test 3 held-out English docs; not AGI", "per_doc": {}, "seeds": [0, 1, 2]}
    for name in DOCS:
        res["per_doc"][name] = {"full": [], "corrupt": []}
    for s in (0, 1, 2):
        m = train(s, book, V, MEM, QUERY)
        for name in DOCS:
            res["per_doc"][name]["full"].append(round(ev(m, docs[name], V, MEM, QUERY, "full", 999 + s), 3))
            res["per_doc"][name]["corrupt"].append(round(ev(m, docs[name], V, MEM, QUERY, "corrupt", 1999 + s), 3))
        print("seed", s, res["per_doc"], flush=True)
    fmeans = [sum(res["per_doc"][n]["full"]) / 3 for n in DOCS]
    cmeans = [sum(res["per_doc"][n]["corrupt"]) / 3 for n in DOCS]
    res["mean_full_across_docs"] = round(sum(fmeans) / 3, 3)
    res["mean_corrupt_across_docs"] = round(sum(cmeans) / 3, 3)
    res["passed_prereg"] = bool(res["mean_full_across_docs"] >= 0.70 and res["mean_corrupt_across_docs"] <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"mean_full": res["mean_full_across_docs"], "mean_corrupt": res["mean_corrupt_across_docs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
