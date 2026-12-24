# -*- coding: utf-8 -*-
"""E5ab 复现：seeds 3/4/5，训练 book，测试 3 份 held-out 英文文档。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v84_e5ab_multidoc import load_texts, train, ev, DOCS

OUT = os.path.join(HERE, "v84b_e5ab_replication_results.json")


def main():
    book, docs, V, MEM, QUERY = load_texts()
    res = {"note": "E5ab replication seeds 3/4/5; cross-corpus 3 docs; not AGI", "per_doc": {}, "seeds": [3, 4, 5]}
    for name in DOCS: res["per_doc"][name] = {"full": [], "corrupt": []}
    for s in (3, 4, 5):
        m = train(s, book, V, MEM, QUERY)
        for name in DOCS:
            res["per_doc"][name]["full"].append(round(ev(m, docs[name], V, MEM, QUERY, "full", 2999 + s), 3))
            res["per_doc"][name]["corrupt"].append(round(ev(m, docs[name], V, MEM, QUERY, "corrupt", 3999 + s), 3))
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
