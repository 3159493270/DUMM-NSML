# -*- coding: utf-8 -*-
"""E5aa：跨语料 + 3 字符 query 噪声（训练 book_analects，测试 Tutorial.md）。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v82_e5z_cross_corpus import load_texts, train, Pointer, MLEN, QLEN, T, D

OUT = os.path.join(HERE, "v83_e5aa_results.json")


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
    book, doc, V, MEM, QUERY = load_texts()
    res = {"note": "E5aa cross-corpus + 3-char query noise; train book, test Tutorial.md; not AGI", "runs": {}}
    for variant in ("noisy", "exact", "corrupt"):
        accs = []
        for s in (0, 1, 2):
            m = train(s, book, V, MEM, QUERY); accs.append(round(ev(m, doc, V, MEM, QUERY, variant, 999 + s), 3))
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    n = res["runs"]["noisy"]["mean"]; e = res["runs"]["exact"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(n >= 0.70 and e >= 0.80 and c <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
