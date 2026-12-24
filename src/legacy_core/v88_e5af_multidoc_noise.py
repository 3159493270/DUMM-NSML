# -*- coding: utf-8 -*-
"""E5af：训练 book，测试 3 份文档 + 3 字符 query 噪声（字符级 pointer）。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v84_e5ab_multidoc import load_texts, train, DOCS
from v82_e5z_cross_corpus import MLEN, QLEN, T

OUT = os.path.join(HERE, "v88_e5af_results.json")


def make_ep(arr, s, MEM, QUERY, variant, gen):
    mem = arr[s:s + MLEN]
    p = int(torch.randint(0, MLEN - QLEN, (1,), generator=gen))
    q = list(mem[p:p + QLEN]); y = mem[p + QLEN]
    if variant in ("noisy", "corrupt"):
        for j in torch.randperm(QLEN, generator=gen)[:3].tolist():
            q[j] = int(torch.randint(0, 40, (1,), generator=gen))
    if variant == "corrupt":
        s2 = int(torch.randint(0, max(1, len(arr) - MLEN), (1,), generator=gen)); mem = arr[s2:s2 + MLEN]
    return [MEM] + mem + [QUERY] + q, y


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
    res = {"note": "E5af cross-corpus 3 docs + 3-char query noise; not AGI", "per_doc": {}}
    for name in DOCS: res["per_doc"][name] = {"noisy": [], "exact": [], "corrupt": []}
    for s in (0, 1, 2):
        m = train(s, book, V, MEM, QUERY) if False else None
        # 训练仍用 book、clean、无位置监督；直接复用 v84 的 train 会返回 m 但 v84 的 train 用 make_ep 无噪声
        from v84_e5ab_multidoc import train as tr
        m = tr(s, book, V, MEM, QUERY)
        for name in DOCS:
            for variant, sd in (("noisy", 999), ("exact", 1999), ("corrupt", 2999)):
                res["per_doc"][name][variant].append(round(ev(m, docs[name], V, MEM, QUERY, variant, sd + s), 3))
        print("seed", s, res["per_doc"], flush=True)
    means = {}
    for variant in ("noisy", "exact", "corrupt"):
        means[variant] = round(sum(sum(res["per_doc"][n][variant]) / 3 for n in DOCS) / 3, 3)
    res["means_across_docs"] = means
    res["passed_prereg"] = bool(means["noisy"] >= 0.70 and means["exact"] >= 0.80 and means["corrupt"] <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"means": means, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
