# -*- coding: utf-8 -*-
"""E5af 复现：seeds 3/4/5，跨语料 3 文档 + 3 字符噪声。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v88_e5af_multidoc_noise import load_texts, train, ev, DOCS

OUT = os.path.join(HERE, "v88b_e5af_replication_results.json")


def main():
    book, docs, V, MEM, QUERY = load_texts()
    res = {"note": "E5af replication seeds 3/4/5; cross-corpus 3 docs + 3-char noise; not AGI", "per_doc": {}}
    for name in DOCS: res["per_doc"][name] = {"noisy": [], "exact": [], "corrupt": []}
    for s in (3, 4, 5):
        m = train(s, book, V, MEM, QUERY)
        for name in DOCS:
            for variant, sd in (("noisy", 1999), ("exact", 2999), ("corrupt", 3999)):
                res["per_doc"][name][variant].append(round(ev(m, docs[name], V, MEM, QUERY, variant, sd + s), 3))
        print("seed", s, res["per_doc"], flush=True)
    means = {v: round(sum(sum(res["per_doc"][n][v]) / 3 for n in DOCS) / 3, 3) for v in ("noisy", "exact", "corrupt")}
    res["means_across_docs"] = means
    res["passed_prereg"] = bool(means["noisy"] >= 0.70 and means["exact"] >= 0.80 and means["corrupt"] <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"means": means, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
